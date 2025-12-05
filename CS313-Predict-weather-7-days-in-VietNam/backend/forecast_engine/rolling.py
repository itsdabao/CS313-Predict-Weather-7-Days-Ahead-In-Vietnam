from __future__ import annotations

from datetime import timedelta
import logging

import pandas as pd

from .preprocess import preprocess_history
from .models import TabularModel, load_scaler, inverse_scale_dict

logger = logging.getLogger(__name__)


def rolling_forecast_tabular(
  model: TabularModel,
  history_raw: pd.DataFrame,
  horizon_days: int = 7,
) -> pd.DataFrame:
  """
  Rolling forecast đơn giản dùng model tabular (XGBoost / RandomForest).
  Hàm tiện ích wrap quanh rolling_forecast_tabular_with_options
  với cấu hình pipeline mặc định (giống lúc train).
  """
  return rolling_forecast_tabular_with_options(
    model,
    history_raw,
    horizon_days=horizon_days,
  )


def rolling_forecast_tabular_with_options(
  model: TabularModel,
  history_raw: pd.DataFrame,
  horizon_days: int = 7,
  *,
  handle_outliers: bool = True,
  outlier_temperature: bool = True,
  use_target_rolling: bool = True,
) -> pd.DataFrame:
  """
  Rolling forecast đơn giản dùng model tabular (XGBoost / RandomForest).
  Lưu ý: đây là bản xấp xỉ, không hoàn toàn trùng với pipeline lúc train
  nhưng đủ để backend hoạt động và bạn có thể tinh chỉnh sau.
  Các tham số:
  - handle_outliers: bật/tắt xử lý outlier IQR.
  - outlier_temperature: nếu False, không áp dụng IQR cho các cột temperature_2m_*.
  - use_target_rolling: nếu False, bỏ các rolling_mean_* cho target (rain_sum, precipitation_hours, ...).
  """
  preds = []
  hist = history_raw.copy()
  scaler = load_scaler()
  logger.info(
    "[rolling] Start rolling_forecast_tabular: model=%s, horizon=%s days, initial_hist_rows=%s",
    model.name,
    horizon_days,
    len(hist),
  )

  for step in range(horizon_days):
    features = preprocess_history(
      hist,
      scaler=scaler,
      handle_outliers=handle_outliers,
      outlier_temperature=outlier_temperature,
      use_target_rolling=use_target_rolling,
    )
    if features.empty:
      break

    X_last = features.iloc[[-1]]
    y_next_scaled = model.predict_targets(X_last).iloc[0].to_dict()
    y_next = inverse_scale_dict(y_next_scaled, scaler)

    preds.append(
      {
        "date": hist["date"].max() + timedelta(days=1),
        **y_next,
      },
    )

    next_row = hist.iloc[[-1]].copy()
    next_row["date"] = next_row["date"] + timedelta(days=1)

    for k, v in y_next.items():
      if k in next_row.columns:
        next_row[k] = v

    hist = pd.concat([hist, next_row], ignore_index=True)
    logger.info("[rolling] step=%s done, hist_rows=%s", step + 1, len(hist))

  out = pd.DataFrame(preds)
  logger.info("[rolling] Completed rolling_forecast_tabular: %s forecast rows", len(out))
  return out