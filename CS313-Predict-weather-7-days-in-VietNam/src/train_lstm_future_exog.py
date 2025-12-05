"""
Train an LSTM that explicitly uses future exogenous features for 7‑day weather
forecast, and compare it against the existing baseline LSTM setup.

Ý tưởng:
  - Đọc lại train/val/test đã preprocess trong data/processed/*.csv
  - Làm lại bước preprocess_data giống Model2.ipynb:
      * sort theo (date, city)
      * drop các cột lag/rolling + date
      * one‑hot encode city (+ season nếu có)
      * đồng bộ cột train/val/test
  - Scale toàn bộ feature bằng MinMaxScaler (0..1) cho X và riêng 8 target cho y.
  - Tạo sample theo kiểu:
      * history: 30 ngày quá khứ
      * future_exog: 7 ngày tiếp theo (dùng data thật trong test để đánh giá offline)
      * target: 7 ngày tiếp theo cho 8 TARGET_COLS
  - Build model LSTM 2 input:
      * Input 1: sequence history (30, n_features)
      * Input 2: sequence future_exog (7, n_features)
      * 2 LSTM chiếu xuống vector, concat, Dense → output (7, 8) ở space scaler_y (sigmoid)
  - Đánh giá MAE/R2 trên test set cho từng target và in ra để so sánh
  - Lưu model + scaler vào thư mục mới: models/rnn_future_exog/

Lưu ý:
  - Script này KHÔNG overwrite model/weight hiện tại (rnn_recursive).
  - Dùng đúng TARGET_COLS như trong Model2.ipynb để so sánh dễ dàng.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras import Model, Sequential
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (
    LSTM,
    Dense,
    Dropout,
    Input,
    Concatenate,
    Reshape,
)


# ============================================================================
# Config
# ============================================================================

N_PAST = 30          # số ngày history
N_FUTURE = 7         # horizon cần dự báo

TARGET_COLS = [
    "surface_pressure_mean",
    "wind_speed_10m_mean",
    "cloudcover_mean",
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "rain_sum",
    "precipitation_hours",
    "weather_code",
]

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"
MODEL_DIR = ROOT_DIR / "models" / "rnn_future_exog"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# Data loading & preprocessing (port từ Model2.ipynb)
# ============================================================================

def load_splits() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
  """Load train/val/test data đã preprocess từ data/processed."""
  train_path = DATA_DIR / "train_data.csv"
  val_path = DATA_DIR / "val_data.csv"
  test_path = DATA_DIR / "test_data.csv"

  if not train_path.exists():
    raise FileNotFoundError(f"train_data.csv not found at {train_path}")

  train_df = pd.read_csv(train_path, parse_dates=["date"])
  val_df = pd.read_csv(val_path, parse_dates=["date"])
  test_df = pd.read_csv(test_path, parse_dates=["date"])

  return train_df, val_df, test_df


def preprocess_data(df: pd.DataFrame, loc_col: str = "city") -> pd.DataFrame:
  """
  Bản rút gọn từ preprocess_data trong Model2.ipynb:
    - sort theo (date, city)
    - drop lag/rolling + date
    - one‑hot city (+ season nếu có)
  """
  df = df.sort_values(by=["date", loc_col]).reset_index(drop=True)

  df_clean = df.copy()

  cols_to_drop = [c for c in df_clean.columns if "lag" in c or "rolling" in c]
  if "date" in df_clean.columns:
    cols_to_drop.append("date")

  df_clean = df_clean.drop(columns=[c for c in cols_to_drop if c in df_clean.columns])

  cols_to_encode: list[str] = []
  if loc_col and loc_col in df_clean.columns:
    cols_to_encode.append(loc_col)
  if "season" in df_clean.columns:
    cols_to_encode.append("season")

  if cols_to_encode:
    df_clean = pd.get_dummies(df_clean, columns=cols_to_encode)

  return df_clean


def align_columns(
  train_clean: pd.DataFrame,
  val_clean: pd.DataFrame,
  test_clean: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
  """
  Đồng bộ cột giữa train/val/test (nhất là sau one‑hot encode).
  """
  cols = train_clean.columns
  val_clean = val_clean.reindex(columns=cols, fill_value=0)
  test_clean = test_clean.reindex(columns=cols, fill_value=0)
  return train_clean, val_clean, test_clean


# ============================================================================
# Sequence builder với future_exog = dữ liệu thật
# ============================================================================

def build_sequences_with_future_exog(
  df: pd.DataFrame,
  n_past: int,
  n_future: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
  """
  Tạo sample dạng:
    - X_hist: (n_samples, n_past, n_features)
    - X_future: (n_samples, n_future, n_features)  # future_exog
    - y: (n_samples, n_future, n_targets)

  Duyệt theo từng city để tránh mix chuỗi của nhiều tỉnh.
  """
  features = df.columns
  target_indices = [df.columns.get_loc(c) for c in TARGET_COLS if c in df.columns]
  if len(target_indices) != len(TARGET_COLS):
    missing = [c for c in TARGET_COLS if c not in df.columns]
    raise ValueError(f"Missing TARGET_COLS in dataframe: {missing}")

  X_hist_list: list[np.ndarray] = []
  X_future_list: list[np.ndarray] = []
  y_list: list[np.ndarray] = []

  if "city" in df.columns:
    city_values = sorted(df["city"].unique())
    city_groups = [df[df["city"] == c] for c in city_values]
  else:
    city_groups = [df]

  for group in city_groups:
    data = group.values  # (T, n_features)
    T_len = data.shape[0]
    if T_len < n_past + n_future:
      continue

    for i in range(n_past, T_len - n_future + 1):
      hist = data[i - n_past : i, :]  # n_past
      fut = data[i : i + n_future, :]  # n_future
      targets = fut[:, target_indices]  # (n_future, n_targets)

      X_hist_list.append(hist)
      X_future_list.append(fut)
      y_list.append(targets)

  X_hist = np.asarray(X_hist_list, dtype=np.float32)
  X_future = np.asarray(X_future_list, dtype=np.float32)
  y = np.asarray(y_list, dtype=np.float32)

  return X_hist, X_future, y


# ============================================================================
# Model với future_exog
# ============================================================================

def build_lstm_future_exog_model(
  n_features: int,
  n_past: int,
  n_future: int,
  n_targets: int,
) -> Model:
  """
  Model 2 input:
    - history: (n_past, n_features)
    - future_exog: (n_future, n_features)
    Output:
    - (n_future, n_targets) ở space scaler_y (0..1) qua sigmoid.
  """
  hist_in = Input(shape=(n_past, n_features), name="hist_input")
  fut_in = Input(shape=(n_future, n_features), name="future_input")

  x_hist = LSTM(128, activation="relu")(hist_in)
  x_hist = Dropout(0.2)(x_hist)

  x_fut = LSTM(64, activation="relu")(fut_in)
  x_fut = Dropout(0.2)(x_fut)

  x = Concatenate(name="concat_history_future")([x_hist, x_fut])
  x = Dense(64, activation="relu")(x)

  out_flat = Dense(n_future * n_targets, activation="sigmoid", name="output_flat")(x)
  out = Reshape((n_future, n_targets), name="output")(out_flat)

  model = Model(inputs=[hist_in, fut_in], outputs=out)
  model.compile(optimizer="adam", loss="mse", metrics=["mae"])
  return model


# ============================================================================
# Evaluation helpers
# ============================================================================

def evaluate_multi_step(
  y_true: np.ndarray,
  y_pred: np.ndarray,
) -> None:
  """
  y_true, y_pred: (n_samples, n_future, n_targets) ở đơn vị thật.
  In R2 & MAE cho từng TARGET_COLS, flatten theo time.
  """
  y_true_flat = y_true.reshape(-1, y_true.shape[-1])
  y_pred_flat = y_pred.reshape(-1, y_pred.shape[-1])

  df_true = pd.DataFrame(y_true_flat, columns=TARGET_COLS)
  df_pred = pd.DataFrame(y_pred_flat, columns=TARGET_COLS)

  print("\n=== Evaluation on test (future_exog from REAL data) ===")
  for col in TARGET_COLS:
    if col == "weather_code":
      # Ở đây ta đang đánh giá regression; classification có thể xử lý riêng nếu cần
      continue
    r2 = r2_score(df_true[col], df_pred[col])
    mae = mean_absolute_error(df_true[col], df_pred[col])
    print(f"{col}: R2 = {r2:.4f} | MAE = {mae:.4f}")


# ============================================================================
# Main training routine
# ============================================================================

def main() -> None:
  print("[INFO] Loading data splits from", DATA_DIR)
  train_df, val_df, test_df = load_splits()

  print("[INFO] Preprocessing (drop lag/rolling, one-hot city/season)...")
  train_clean = preprocess_data(train_df)
  val_clean = preprocess_data(val_df)
  test_clean = preprocess_data(test_df)

  train_clean, val_clean, test_clean = align_columns(train_clean, val_clean, test_clean)

  # Scale X
  scaler_X = MinMaxScaler(feature_range=(0, 1))
  X_train_all = scaler_X.fit_transform(train_clean)
  X_val_all = scaler_X.transform(val_clean)
  X_test_all = scaler_X.transform(test_clean)

  # Scale y (8 target)
  scaler_y = MinMaxScaler(feature_range=(0, 1))
  y_train_targets = scaler_y.fit_transform(train_clean[TARGET_COLS])
  y_val_targets = scaler_y.transform(val_clean[TARGET_COLS])
  y_test_targets = scaler_y.transform(test_clean[TARGET_COLS])

  # Gắn lại y_targets vào vị trí tương ứng trong X_all để build sequence dễ dàng
  target_indices = [train_clean.columns.get_loc(c) for c in TARGET_COLS]
  X_train_scaled = X_train_all.copy()
  X_val_scaled = X_val_all.copy()
  X_test_scaled = X_test_all.copy()

  for idx, col in zip(target_indices, TARGET_COLS):
    X_train_scaled[:, idx] = y_train_targets[:, TARGET_COLS.index(col)]
    X_val_scaled[:, idx] = y_val_targets[:, TARGET_COLS.index(col)]
    X_test_scaled[:, idx] = y_test_targets[:, TARGET_COLS.index(col)]

  # Build sequences (history + future_exog + 7‑step target) cho train/val/test
  print("[INFO] Building sequences with future_exog from REAL data...")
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

  print(f"[INFO] Shapes:")
  print(f"  X_hist_train: {Xh_train.shape}")
  print(f"  X_future_train: {Xf_train.shape}")
  print(f"  y_train: {y_train.shape}")

  print("[INFO] Building LSTM model with future_exog...")
  model = build_lstm_future_exog_model(
    n_features=n_features,
    n_past=N_PAST,
    n_future=N_FUTURE,
    n_targets=n_targets,
  )
  model.summary()

  early_stop = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True,
  )

  print("[INFO] Training...")
  history = model.fit(
    {"hist_input": Xh_train, "future_input": Xf_train},
    y_train,
    epochs=50,
    batch_size=32,
    validation_data=(
      {"hist_input": Xh_val, "future_input": Xf_val},
      y_val,
    ),
    callbacks=[early_stop],
    verbose=1,
  )

  # Evaluate trên test
  print("[INFO] Evaluating on test...")
  y_pred_scaled = model.predict(
    {"hist_input": Xh_test, "future_input": Xf_test},
    verbose=0,
  )

  # Inverse target → đơn vị thật
  n_samples_test = y_pred_scaled.shape[0]
  y_pred_flat = y_pred_scaled.reshape(-1, n_targets)
  y_test_flat = y_test.reshape(-1, n_targets)

  y_pred_real_flat = scaler_y.inverse_transform(y_pred_flat)
  y_test_real_flat = scaler_y.inverse_transform(y_test_flat)

  y_pred_real = y_pred_real_flat.reshape(n_samples_test, N_FUTURE, n_targets)
  y_test_real = y_test_real_flat.reshape(n_samples_test, N_FUTURE, n_targets)

  evaluate_multi_step(y_test_real, y_pred_real)

  # Lưu model + scaler vào thư mục riêng
  model_path = MODEL_DIR / "lstm_future_exog_7days.keras"
  scaler_X_path = MODEL_DIR / "scaler_X_future_exog.pkl"
  scaler_y_path = MODEL_DIR / "scaler_y_future_exog.pkl"

  print(f"[INFO] Saving model to {model_path}")
  model.save(model_path)

  print(f"[INFO] Saving scalers to {scaler_X_path} & {scaler_y_path}")
  joblib.dump(scaler_X, scaler_X_path)
  joblib.dump(scaler_y, scaler_y_path)

  print("[INFO] Done. You can now compare these metrics with the original LSTM.")


if __name__ == "__main__":
  # Disable TF INFO logs for cleaner output (optional)
  os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
  tf.get_logger().setLevel("ERROR")
  main()

