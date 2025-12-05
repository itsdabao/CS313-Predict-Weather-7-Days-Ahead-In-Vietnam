from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import logging

from .forecast_engine import (
  CITY_REGISTRY,
  get_forecast_cached,
  get_history_days,
  warm_forecast_cache,
)


class ForecastRequest(BaseModel):
  cityId: str = Field(..., description="City identifier, e.g. VN-HN")
  model: str = Field("xgboost", description="Model key: xgboost | random_forest")
  horizonDays: int = Field(7, ge=1, le=14)


app = FastAPI(title="Vietnam Weather Forecast API")

logger = logging.getLogger(__name__)


@app.get("/api/cities")
def list_cities():
  return [
    {
      "id": c.id,
      "name": c.name,
      "region": c.region,
      "lat": c.latitude,
      "lon": c.longitude,
    }
    for c in CITY_REGISTRY.values()
  ]


@app.post("/api/forecast")
def forecast(req: ForecastRequest):
  raw_model_key = req.model.lower()
  model_key = raw_model_key.replace("-", "_")

  if model_key not in ("xgboost", "random_forest", "lstm"):
    raise HTTPException(status_code=400, detail="Unsupported model key")

  try:
    logger.info(
      "[api] /api/forecast called: cityId=%s, model=%s, horizonDays=%s",
      req.cityId,
      model_key,
      req.horizonDays,
    )
    result = get_forecast_cached(req.cityId, model_key, req.horizonDays)
  except Exception as exc:  # noqa: BLE001
    logger.exception("[api] forecast error for cityId=%s, model=%s", req.cityId, model_key)
    raise HTTPException(status_code=500, detail=str(exc)) from exc

  return result


@app.get("/api/history")
def history(cityId: str, days: int = 14):
  """
  Trả về dữ liệu thô N ngày gần nhất cho 1 thành phố
  để tiện visualize / debug model.
  """
  try:
    data = get_history_days(cityId, days)
  except Exception as exc:  # noqa: BLE001
    raise HTTPException(status_code=500, detail=str(exc)) from exc

  return {
    "cityId": cityId,
    "days": days,
    "history": data,
  }


@app.get("/health")
def health():
  return {"status": "ok"}


@app.on_event("startup")
def _warm_cache_on_startup() -> None:
  """
  Khi backend khởi động, tính sẵn forecast cho tất cả city
  với 2 model tabular (XGBoost + Random Forest).

  Như vậy pipeline crawl + preprocess + predict sẽ chạy
  trong nền ngay từ đầu; khi frontend POST /api/forecast
  thì đa số trường hợp chỉ đọc lại kết quả đã có.
  """
  try:
    logger.info("[api] warming forecast cache on startup...")
    # Warm luôn cả 3 model (XGBoost, Random Forest, LSTM).
    # Nếu môi trường chưa cài TensorFlow, phần LSTM sẽ log lỗi
    # nhưng API vẫn hoạt động bình thường cho các model còn lại.
    warm_forecast_cache(horizon_days=7, models=("xgboost", "random_forest", "lstm"))
    logger.info("[api] warm_forecast_cache finished")
  except Exception:  # noqa: BLE001
    logger.exception("[api] warm_forecast_cache failed – API vẫn hoạt động bình thường")
