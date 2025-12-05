from __future__ import annotations

from typing import Literal
from datetime import timedelta
import logging
import pandas as pd
from threading import Lock

from .config import CITY_REGISTRY
from .data_source import fetch_raw_history
from .formatter import format_days
from .models import (
  load_scaler,
  load_tabular_model,
  load_lstm_sequence_model,
  LSTMSequenceModel,
)
from .preprocess import preprocess_history
from .rolling import rolling_forecast_tabular

logger = logging.getLogger(__name__)


SupportedModelKey = Literal["xgboost", "random_forest", "lstm"]


# Simple in‑memory cache để tránh phải crawl + preprocess
# lặp lại mỗi lần frontend đổi model / reload.
_FORECAST_CACHE: dict[tuple[str, SupportedModelKey, int], dict] = {}
_CACHE_LOCK = Lock()


def _calibrate_temperature_with_history(
  pred_df: pd.DataFrame,
  history_raw: pd.DataFrame,
  *,
  target_col: str = "temperature_2m_mean",
  history_days: int = 30,
  min_ratio: float = 0.8,
  max_ratio: float = 2.0,
) -> pd.DataFrame:
  """
  Heuristic: nếu chuỗi dự báo quá phẳng so với lịch sử gần đây,
  scale lại biên độ temperature_2m_mean dựa trên độ lệch chuẩn lịch sử.

  - history_days: số ngày gần nhất dùng để ước lượng biên độ lịch sử.
  - min_ratio: nếu std(pred) >= min_ratio * std(history) thì giữ nguyên.
  - max_ratio: giới hạn hệ số scale để tránh giá trị quá cực đoan.
  """
  if target_col not in pred_df.columns or target_col not in history_raw.columns:
    return pred_df

  hist = history_raw.sort_values("date").tail(history_days)
  hist_series = hist[target_col].dropna()
  pred_series = pred_df[target_col].dropna()

  if len(hist_series) < 2 or len(pred_series) < 2:
    return pred_df

  hist_std = float(hist_series.std())
  pred_std = float(pred_series.std())
  if hist_std <= 0 or pred_std <= 0:
    return pred_df

  # Nếu dự báo đã có biên độ tương đương lịch sử thì không chỉnh
  if pred_std >= min_ratio * hist_std:
    return pred_df

  factor = hist_std / pred_std
  factor = max(1.0, min(factor, max_ratio))

  mean_pred = float(pred_series.mean())
  adjusted = (pred_df[target_col] - mean_pred) * factor + mean_pred

  # Giới hạn trong khoảng +/- 2°C so với min/max lịch sử để tránh outlier
  min_val = float(hist_series.min()) - 2.0
  max_val = float(hist_series.max()) + 2.0

  out = pred_df.copy()
  out[target_col] = adjusted.clip(lower=min_val, upper=max_val)
  logger.info(
    "[engine] Calibrated temperature amplitude: hist_std=%.3f, pred_std=%.3f, factor=%.3f",
    hist_std,
    pred_std,
    factor,
  )
  return out


def get_history_days(city_id: str, days: int = 14) -> list[dict]:
  """
  Trả về dữ liệu thô 14 ngày gần nhất cho 1 city,
  dùng để debug / visualize ở frontend hoặc Swagger.
  """
  if city_id not in CITY_REGISTRY:
    raise ValueError(f"Unknown city id: {city_id}")

  city = CITY_REGISTRY[city_id]
  hist_raw = fetch_raw_history(city, days=days)
  out: list[dict] = []
  for _, row in hist_raw.iterrows():
    item = row.to_dict()
    if isinstance(item.get("date"), (pd.Timestamp,)):
      item["date"] = item["date"].strftime("%Y-%m-%d")
    out.append(item)
  return out


def _prepare_lstm_features(history_raw, scaler):
  """
  Tạo feature cho LSTM giống như preprocess_data trong Model2.ipynb:
  - chạy Preprocess + scaler robust
  - bỏ các cột lag/rolling + date
  - one-hot encode cột city (và season nếu có)
  """
  processed = preprocess_history(history_raw, scaler=scaler)
  if processed.empty:
    raise ValueError("Not enough history after preprocessing for LSTM")

  df = processed.copy().sort_values(["city", "date"])

  cols_to_drop = [c for c in df.columns if "lag" in c or "rolling" in c]
  if "date" in df.columns:
    cols_to_drop.append("date")
  df_clean = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

  cols_to_encode: list[str] = []
  if "city" in df_clean.columns:
    cols_to_encode.append("city")
  if "season" in df_clean.columns:
    cols_to_encode.append("season")

  if cols_to_encode:
    df_clean = pd.get_dummies(df_clean, columns=cols_to_encode)

  return df_clean


def _generate_forecast_lstm(city_id: str, horizon_days: int) -> dict:
  city = CITY_REGISTRY[city_id]
  logger.info("[engine] LSTM generate_forecast start: city=%s, horizon=%s", city_id, horizon_days)

  # LSTM cần nhiều history hơn: lấy ~60 ngày để đảm bảo đủ N_PAST=30 + lag
  history_raw = fetch_raw_history(city, days=60)
  logger.info("[engine] LSTM history_raw shape=%s", history_raw.shape)

  scaler = load_scaler()
  lstm_features = _prepare_lstm_features(history_raw, scaler=scaler)

  lstm_model: LSTMSequenceModel = load_lstm_sequence_model()

  preds_targets_df = lstm_model.recursive_predict(lstm_features, horizon_days=horizon_days)

  last_date = history_raw["date"].max()
  preds_targets_df["date"] = [last_date + timedelta(days=i + 1) for i in range(horizon_days)]

  # Điều chỉnh nhẹ biên độ nhiệt độ dự báo dựa trên history_raw
  preds_targets_df = _calibrate_temperature_with_history(preds_targets_df, history_raw)

  days = format_days(preds_targets_df)
  logger.info("[engine] LSTM generate_forecast done: %s days returned", len(days))
  return {
    "cityId": city_id,
    "model": "lstm",
    "days": days,
  }


def generate_forecast(
  city_id: str,
  model_key: SupportedModelKey,
  horizon_days: int = 7,
) -> dict:
  if city_id not in CITY_REGISTRY:
    raise ValueError(f"Unknown city id: {city_id}")

  if model_key == "lstm":
    return _generate_forecast_lstm(city_id, horizon_days)

  city = CITY_REGISTRY[city_id]
  logger.info("[engine] generate_forecast start: city=%s, model=%s, horizon=%s", city_id, model_key, horizon_days)

  history_raw = fetch_raw_history(city, days=14)
  logger.info("[engine] history_raw shape=%s", history_raw.shape)

  scaler = load_scaler()
  processed = preprocess_history(history_raw, scaler=scaler)
  if processed.empty:
    raise ValueError("Not enough history after preprocessing")

  feature_columns = [c for c in processed.columns if c not in ("city", "latitude", "longitude", "date")]
  model = load_tabular_model(model_key, feature_columns)

  pred_df = rolling_forecast_tabular(model, history_raw, horizon_days=horizon_days)

  # Điều chỉnh nhẹ biên độ nhiệt độ dự báo dựa trên history_raw
  pred_df = _calibrate_temperature_with_history(pred_df, history_raw)

  days = format_days(pred_df)
  logger.info("[engine] generate_forecast done: %s days returned", len(days))
  return {
    "cityId": city_id,
    "model": model_key,
    "days": days,
  }


def get_forecast_cached(
  city_id: str,
  model_key: SupportedModelKey,
  horizon_days: int = 7,
) -> dict:
  """
  Lớp wrapper có cache:
  - Nếu đã tính forecast cho (city, model, horizon) rồi thì trả thẳng từ RAM.
  - Nếu chưa có thì chạy generate_forecast rồi lưu vào cache.

  Điều này cho phép pipeline crawl + preprocess + predict chạy
  trước (ở startup hoặc trong nền), frontend khi POST chỉ đọc lại
  kết quả đã có nên phản hồi sẽ nhanh hơn.
  """
  key = (city_id, model_key, horizon_days)

  with _CACHE_LOCK:
    cached = _FORECAST_CACHE.get(key)

  if cached is not None:
    logger.info(
      "[engine] cache hit for city=%s, model=%s, horizon=%s",
      city_id,
      model_key,
      horizon_days,
    )
    return cached

  logger.info(
    "[engine] cache miss – generating forecast for city=%s, model=%s, horizon=%s",
    city_id,
    model_key,
    horizon_days,
  )
  result = generate_forecast(city_id, model_key, horizon_days)

  with _CACHE_LOCK:
    _FORECAST_CACHE[key] = result

  return result


def warm_forecast_cache(
  horizon_days: int = 7,
  models: tuple[SupportedModelKey, ...] = ("xgboost", "random_forest"),
) -> None:
  """
  Chạy trước ở background / startup để tính sẵn forecast
  cho tất cả city + model (mặc định chỉ tabular model).
  Có thể truyền thêm 'lstm' trong tham số models nếu
  môi trường đã cài TensorFlow và chấp nhận warm‑up lâu hơn.
  """
  for city_id in CITY_REGISTRY.keys():
    for model_key in models:
      try:
        logger.info(
          "[engine] warm_forecast_cache: precomputing city=%s, model=%s, horizon=%s",
          city_id,
          model_key,
          horizon_days,
        )
        get_forecast_cached(city_id, model_key, horizon_days)
      except Exception as exc:  # noqa: BLE001
        logger.exception(
          "[engine] warm_forecast_cache error for city=%s, model=%s: %s",
          city_id,
          model_key,
          exc,
        )
