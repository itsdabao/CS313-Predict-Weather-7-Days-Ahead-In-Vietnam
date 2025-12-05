"""
Train a history-only LSTM student model using distillation from the
future-exogenous teacher model (trained in train_lstm_future_exog.py).

Ý tưởng:
  - Teacher: LSTM đã train với 2 input (history + future_exog) và output 7 ngày.
  - Student: LSTM chỉ dùng history (30 ngày), nhưng cố gắng:
        * khớp ground-truth 7 ngày (y_true)
        * bắt chước output của teacher (y_teacher)
    => loss = MSE(student, y_true) + lambda * MSE(student, y_teacher)

  - Sau khi train, student có thể predict 7 ngày tới chỉ từ 30 ngày history,
    không cần future_exog nữa, nhưng được "học đường đi" từ teacher.

  - Model + scaler của student được lưu riêng trong models/rnn_student_distill/,
    KHÔNG overwrite model rnn_future_exog hiện tại.
"""

from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, r2_score
from tensorflow.keras import Model
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (
  LSTM,
  Dense,
  Dropout,
  Input,
  Reshape,
)

from train_lstm_future_exog import (
  ROOT_DIR,
  DATA_DIR,
  TARGET_COLS,
  N_PAST,
  N_FUTURE,
  preprocess_data,
  align_columns,
  build_sequences_with_future_exog,
)


# Thư mục chứa teacher (đã tạo bởi train_lstm_future_exog.py)
TEACHER_MODEL_DIR = ROOT_DIR / "models" / "rnn_future_exog"
TEACHER_MODEL_PATH = TEACHER_MODEL_DIR / "lstm_future_exog_7days.keras"
TEACHER_SCALER_X_PATH = TEACHER_MODEL_DIR / "scaler_X_future_exog.pkl"
TEACHER_SCALER_Y_PATH = TEACHER_MODEL_DIR / "scaler_y_future_exog.pkl"

# Thư mục lưu student mới
STUDENT_MODEL_DIR = ROOT_DIR / "models" / "rnn_student_distill"
STUDENT_MODEL_DIR.mkdir(parents=True, exist_ok=True)

LAMBDA_DISTILL = 0.5  # trọng số cho loss teacher vs loss data


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
  train_path = DATA_DIR / "train_data.csv"
  val_path = DATA_DIR / "val_data.csv"
  test_path = DATA_DIR / "test_data.csv"

  if not train_path.exists():
    raise FileNotFoundError(f"train_data.csv not found at {train_path}")

  train_df = pd.read_csv(train_path, parse_dates=["date"])
  val_df = pd.read_csv(val_path, parse_dates=["date"])
  test_df = pd.read_csv(test_path, parse_dates=["date"])
  return train_df, val_df, test_df


def build_student_model(n_features: int, n_past: int, n_future: int, n_targets: int) -> Model:
  """
  Student: chỉ dùng history (n_past, n_features), output (n_future, n_targets).
  """
  hist_in = Input(shape=(n_past, n_features), name="hist_input")

  x = LSTM(128, activation="relu", return_sequences=True)(hist_in)
  x = Dropout(0.2)(x)
  x = LSTM(64, activation="relu")(x)
  x = Dropout(0.2)(x)

  x = Dense(64, activation="relu")(x)
  out_flat = Dense(n_future * n_targets, activation="sigmoid", name="output_flat")(x)
  out = Reshape((n_future, n_targets), name="output")(out_flat)

  model = Model(inputs=hist_in, outputs=out)
  return model


def make_distillation_targets(
  y_true_scaled: np.ndarray,
  y_teacher_scaled: np.ndarray,
) -> np.ndarray:
  """
  Kết hợp y_true và y_teacher thành một tensor để tiện xử lý trong custom loss.
  Shape:
    - y_true_scaled:    (N, n_future, n_targets)
    - y_teacher_scaled: (N, n_future, n_targets)
    - return:           (N, n_future, 2 * n_targets)
  """
  if y_true_scaled.shape != y_teacher_scaled.shape:
    raise ValueError("y_true_scaled and y_teacher_scaled must have same shape")

  return np.concatenate([y_true_scaled, y_teacher_scaled], axis=-1)


def distillation_loss(y_true_combined: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
  """
  y_true_combined chứa [y_true, y_teacher] ghép trên last axis.
  """
  n_targets = len(TARGET_COLS)
  y_true = y_true_combined[..., :n_targets]
  y_teacher = y_true_combined[..., n_targets:]

  loss_data = tf.reduce_mean(tf.square(y_pred - y_true))
  loss_teacher = tf.reduce_mean(tf.square(y_pred - y_teacher))

  return loss_data + LAMBDA_DISTILL * loss_teacher


def evaluate_student(
  scaler_y,
  y_true_scaled: np.ndarray,
  y_pred_scaled: np.ndarray,
) -> None:
  """
  Đánh giá student trên test: inverse_transform về đơn vị thật và in R2/MAE.
  """
  n_targets = len(TARGET_COLS)
  n_future = y_true_scaled.shape[1]

  # flatten time + sample
  y_true_flat = y_true_scaled.reshape(-1, n_targets)
  y_pred_flat = y_pred_scaled.reshape(-1, n_targets)

  y_true_real = scaler_y.inverse_transform(y_true_flat)
  y_pred_real = scaler_y.inverse_transform(y_pred_flat)

  df_true = pd.DataFrame(y_true_real, columns=TARGET_COLS)
  df_pred = pd.DataFrame(y_pred_real, columns=TARGET_COLS)

  print("\n=== Student LSTM (history-only, distilled) – Evaluation on test ===")
  for col in TARGET_COLS:
    if col == "weather_code":
      # Ở đây đang đánh giá regression; classification có thể thêm sau
      continue
    r2 = r2_score(df_true[col], df_pred[col])
    mae = mean_absolute_error(df_true[col], df_pred[col])
    print(f"{col}: R2 = {r2:.4f} | MAE = {mae:.4f}")


def main() -> None:
  print("[STUDENT] Loading teacher model & scalers...")
  if not TEACHER_MODEL_PATH.exists():
    raise FileNotFoundError(
      f"Teacher model not found at {TEACHER_MODEL_PATH}. "
      "Please run train_lstm_future_exog.py first.",
    )

  teacher_model = tf.keras.models.load_model(TEACHER_MODEL_PATH)
  scaler_X = joblib.load(TEACHER_SCALER_X_PATH)
  scaler_y = joblib.load(TEACHER_SCALER_Y_PATH)

  print("[STUDENT] Loading data splits...")
  train_df, val_df, test_df = load_splits()

  print("[STUDENT] Preprocessing (drop lag/rolling, one-hot city/season)...")
  train_clean = preprocess_data(train_df)
  val_clean = preprocess_data(val_df)
  test_clean = preprocess_data(test_df)

  train_clean, val_clean, test_clean = align_columns(train_clean, val_clean, test_clean)

  # Scale X bằng scaler_X của teacher
  X_train_all = scaler_X.transform(train_clean)
  X_val_all = scaler_X.transform(val_clean)
  X_test_all = scaler_X.transform(test_clean)

  # Scale y cho TARGET_COLS bằng scaler_y của teacher
  y_train_targets = scaler_y.transform(train_clean[TARGET_COLS])
  y_val_targets = scaler_y.transform(val_clean[TARGET_COLS])
  y_test_targets = scaler_y.transform(test_clean[TARGET_COLS])

  # Gắn lại y_targets vào vị trí cột tương ứng
  target_indices = [train_clean.columns.get_loc(c) for c in TARGET_COLS]
  X_train_scaled = X_train_all.copy()
  X_val_scaled = X_val_all.copy()
  X_test_scaled = X_test_all.copy()

  for idx, col in zip(target_indices, TARGET_COLS):
    X_train_scaled[:, idx] = y_train_targets[:, TARGET_COLS.index(col)]
    X_val_scaled[:, idx] = y_val_targets[:, TARGET_COLS.index(col)]
    X_test_scaled[:, idx] = y_test_targets[:, TARGET_COLS.index(col)]

  # Build sequences với future_exog thật – dùng để:
  #   - tạo y_true (7 bước)
  #   - feed teacher để lấy y_teacher
  print("[STUDENT] Building sequences (history + future_exog)...")
  train_scaled_df = pd.DataFrame(X_train_scaled, columns=train_clean.columns)
  val_scaled_df = pd.DataFrame(X_val_scaled, columns=val_clean.columns)
  test_scaled_df = pd.DataFrame(X_test_scaled, columns=test_clean.columns)

  Xh_train, Xf_train, y_train = build_sequences_with_future_exog(
    train_scaled_df,
    N_PAST,
    N_FUTURE,
  )
  Xh_val, Xf_val, y_val = build_sequences_with_future_exog(
    val_scaled_df,
    N_PAST,
    N_FUTURE,
  )
  Xh_test, Xf_test, y_test = build_sequences_with_future_exog(
    test_scaled_df,
    N_PAST,
    N_FUTURE,
  )

  n_features = Xh_train.shape[-1]
  n_targets = len(TARGET_COLS)

  print(f"[STUDENT] Shapes:")
  print(f"  X_hist_train: {Xh_train.shape}")
  print(f"  X_future_train: {Xf_train.shape}")
  print(f"  y_train: {y_train.shape}")

  # Lấy prediction của teacher (scaled, vì teacher output sigmoid)
  print("[STUDENT] Computing teacher predictions on train/val/test...")
  y_teacher_train = teacher_model.predict(
    {"hist_input": Xh_train, "future_input": Xf_train},
    verbose=0,
  )
  y_teacher_val = teacher_model.predict(
    {"hist_input": Xh_val, "future_input": Xf_val},
    verbose=0,
  )
  y_teacher_test = teacher_model.predict(
    {"hist_input": Xh_test, "future_input": Xf_test},
    verbose=0,
  )

  # Tạo y_combined = [y_true, y_teacher] dùng cho distillation_loss
  y_train_combined = make_distillation_targets(y_train, y_teacher_train)
  y_val_combined = make_distillation_targets(y_val, y_teacher_val)

  # Build student model (history-only)
  print("[STUDENT] Building student model (history-only)...")
  student_model = build_student_model(
    n_features=n_features,
    n_past=N_PAST,
    n_future=N_FUTURE,
    n_targets=n_targets,
  )
  student_model.compile(optimizer="adam", loss=distillation_loss)
  student_model.summary()

  early_stop = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True,
  )

  print("[STUDENT] Training student with distillation...")
  history = student_model.fit(
    Xh_train,
    y_train_combined,
    epochs=50,
    batch_size=32,
    validation_data=(Xh_val, y_val_combined),
    callbacks=[early_stop],
    verbose=1,
  )

  # Đánh giá trên test
  print("[STUDENT] Evaluating student on test...")
  y_student_test_scaled = student_model.predict(Xh_test, verbose=0)

  evaluate_student(
    scaler_y=scaler_y,
    y_true_scaled=y_test,
    y_pred_scaled=y_student_test_scaled,
  )

  # Lưu student model + 2 scaler (reuse scalers của teacher nhưng copy path riêng)
  student_model_path = STUDENT_MODEL_DIR / "lstm_student_distill_7days.keras"
  scaler_X_path = STUDENT_MODEL_DIR / "scaler_X_student_distill.pkl"
  scaler_y_path = STUDENT_MODEL_DIR / "scaler_y_student_distill.pkl"

  print(f"[STUDENT] Saving student model to {student_model_path}")
  student_model.save(student_model_path)

  print(f"[STUDENT] Saving student scalers to {scaler_X_path} & {scaler_y_path}")
  joblib.dump(scaler_X, scaler_X_path)
  joblib.dump(scaler_y, scaler_y_path)

  print("[STUDENT] Done. Compare these metrics with teacher & original LSTM.")


if __name__ == "__main__":
  os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
  tf.get_logger().setLevel("ERROR")
  main()