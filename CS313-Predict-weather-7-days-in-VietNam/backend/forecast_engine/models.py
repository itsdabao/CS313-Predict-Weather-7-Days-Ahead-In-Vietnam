from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import joblib
import numpy as np
import pandas as pd

from .config import MODEL_PATHS, SCALER_PATH


@dataclass
class TabularModel:
  name: str
  models: Dict[str, object]
  feature_columns: Iterable[str]
  model_features: Dict[str, List[str]]

  def predict_targets(self, X: pd.DataFrame) -> pd.DataFrame:
    """
    Dự báo cho tất cả targets bằng model tabular.

    Quan trọng: dùng đúng tập feature mà từng model đã train.
    - Nếu model có thuộc tính feature_names_in_ (sklearn 1.0+), ưu tiên dùng.
    - Nếu không, fallback sang feature_columns chung.
    """
    preds: Dict[str, np.ndarray] = {}

    for target, model in self.models.items():
      cols = self.model_features.get(target) or list(self.feature_columns)
      missing = [c for c in cols if c not in X.columns]
      if missing:
        raise ValueError(f"Missing features for target '{target}': {missing}")

      X_sub = X[cols]
      preds[target] = model.predict(X_sub)

    return pd.DataFrame(preds, index=X.index)


def load_tabular_model(model_key: str, feature_columns: Iterable[str]) -> TabularModel:
  model_paths = MODEL_PATHS[model_key]
  models: Dict[str, object] = {}
  model_features: Dict[str, List[str]] = {}

  for target, path in model_paths.items():
    if not Path(path).exists():
      continue
    mdl = joblib.load(path)
    models[target] = mdl

    if hasattr(mdl, "feature_names_in_"):
      model_features[target] = list(mdl.feature_names_in_)
    else:
      model_features[target] = list(feature_columns)

  return TabularModel(
    name=model_key,
    models=models,
    feature_columns=list(feature_columns),
    model_features=model_features,
  )


def load_scaler():
  if SCALER_PATH.exists():
    return joblib.load(SCALER_PATH)
  return None


def inverse_scale_dict(values: Dict[str, float], scaler) -> Dict[str, float]:
  """
  Unscale a dict of predictions produced in RobustScaler space
  back to the original data space.

  - Chỉ áp dụng cho những key có trong scaler.feature_names_in_.
  - Nếu scaler không tồn tại hoặc không có thuộc tính cần thiết,
    trả về values gốc.
  """
  if scaler is None:
    return values

  feature_names = list(getattr(scaler, "feature_names_in_", []))
  scales = getattr(scaler, "scale_", None)
  centers = getattr(scaler, "center_", None)

  if not feature_names or scales is None or centers is None:
    return values

  out: Dict[str, float] = {}
  for key, val in values.items():
    if key in feature_names:
      idx = feature_names.index(key)
      out[key] = float(val) * float(scales[idx]) + float(centers[idx])
    else:
      out[key] = val

  return out


# ============================================================================
# LSTM sequence model (multi-output, recursive)
# ============================================================================

LSTM_TARGET_COLS: List[str] = [
  "surface_pressure_mean",
  "wind_speed_10m_mean",
  "cloudcover_mean",
  "temperature_2m_mean",
  "relative_humidity_2m_mean",
  "rain_sum",
  "precipitation_hours",
  "weather_code",
]


@dataclass
class LSTMSequenceModel:
  """
  Wrapper cho model LSTM recursive 8 features.

  - model: tf.keras model đã load từ .keras
  - scaler_X: MinMaxScaler cho input features (fit trên train_clean)
  - scaler_y: MinMaxScaler cho 8 target (fit trên TARGET_COLS)
  - feature_names: thứ tự cột input mà scaler_X mong đợi
  - target_indices: index các TARGET_COLS trong feature_names
  - n_past: số ngày quá khứ dùng cho 1 sequence (N_PAST trong Model2.ipynb, mặc định 30)
  """

  name: str
  model: object
  scaler_X: object
  scaler_y: object
  feature_names: List[str]
  target_indices: List[int]
  n_past: int = 30

  def ensure_feature_order(self, df: pd.DataFrame) -> pd.DataFrame:
    """
    Căn lại thứ tự và đầy đủ cột theo feature_names.
    Thiếu cột -> thêm với 0, thừa cột -> bỏ đi.
    """
    X = df.copy()
    for col in self.feature_names:
      if col not in X.columns:
        X[col] = 0.0
    X = X[self.feature_names]
    return X

  def build_initial_sequence(self, X_df: pd.DataFrame) -> Optional[np.ndarray]:
    """
    Tạo sequence (1, n_past, n_features) từ X_df đã align cột.
    Nếu số dòng < n_past thì trả None.
    """
    if len(X_df) < self.n_past:
      return None

    X_ordered = self.ensure_feature_order(X_df)
    X_scaled = self.scaler_X.transform(X_ordered.values)
    seq = X_scaled[-self.n_past :, :]  # (n_past, n_features)
    return seq.reshape(1, self.n_past, -1)

  def recursive_predict(self, X_df: pd.DataFrame, horizon_days: int) -> pd.DataFrame:
    """
    Dự báo horizon_days ngày theo kiểu recursive.
    - X_df: DataFrame features gần hiện tại (ít nhất n_past dòng)
    """
    init_seq = self.build_initial_sequence(X_df)
    if init_seq is None:
      raise ValueError(f"Not enough history for LSTM (need >= {self.n_past} days)")

    current_seq = init_seq.copy()
    # exogenous tương lai tạm thời: dùng hàng cuối cùng lặp lại
    last_row = self.scaler_X.transform(self.ensure_feature_order(X_df.iloc[[-1]]).values)[0]
    future_exog = np.repeat(last_row.reshape(1, -1), horizon_days, axis=0)

    preds_scaled: List[np.ndarray] = []

    for i in range(horizon_days):
      pred_scaled = self.model.predict(current_seq, verbose=0)[0]  # (8,)
      preds_scaled.append(pred_scaled)

      next_row = future_exog[i].copy()
      np.put(next_row, self.target_indices, pred_scaled)

      next_row = next_row.reshape(1, 1, -1)
      current_seq = np.append(current_seq[:, 1:, :], next_row, axis=1)

    preds_scaled_arr = np.array(preds_scaled)  # (horizon, 8)
    preds = self.scaler_y.inverse_transform(preds_scaled_arr)
    return pd.DataFrame(preds, columns=LSTM_TARGET_COLS)


def load_lstm_sequence_model() -> LSTMSequenceModel:
  """
  Load model LSTM recursive 8 features + scaler_X, scaler_y.
  Hàm này chỉ lo việc load & wrap; pipeline xử lý feature sẽ được engine sử dụng sau.
  """
  try:
    import tensorflow as tf  # type: ignore[import-untyped]
  except Exception as exc:  # noqa: BLE001
    raise ImportError("TensorFlow is required to load LSTM model") from exc

  paths = MODEL_PATHS["lstm"]
  model_path = Path(paths["sequence"])
  scaler_X_path = Path(paths["scaler_X"])
  scaler_y_path = Path(paths["scaler_y"])

  if not model_path.exists():
    raise FileNotFoundError(f"LSTM model file not found: {model_path}")
  if not scaler_X_path.exists() or not scaler_y_path.exists():
    raise FileNotFoundError("LSTM scalers (X or y) not found")

  model = tf.keras.models.load_model(model_path)
  scaler_X = joblib.load(scaler_X_path)
  scaler_y = joblib.load(scaler_y_path)

  # Lấy danh sách cột input mà scaler_X đã fit
  if hasattr(scaler_X, "feature_names_in_"):
    feature_names = list(scaler_X.feature_names_in_)
  else:
    # Fallback: người dùng cần truyền thủ công nếu scaler không lưu tên cột
    raise AttributeError("scaler_X does not have feature_names_in_. Cannot infer input features.")

  target_indices = [feature_names.index(col) for col in LSTM_TARGET_COLS]

  return LSTMSequenceModel(
    name="lstm",
    model=model,
    scaler_X=scaler_X,
    scaler_y=scaler_y,
    feature_names=feature_names,
    target_indices=target_indices,
    n_past=30,
  )
