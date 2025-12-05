from __future__ import annotations

from datetime import datetime

import pandas as pd


def _map_code_to_type(code: int) -> str:
  if code == 0:
    return "Sunny"
  if code in (1, 2):
    return "Cloudy"
  if code in (3, 4):
    return "Rainy"
  return "Stormy"


def format_days(pred_df: pd.DataFrame) -> list[dict]:
  days: list[dict] = []
  for _, row in pred_df.iterrows():
    date: datetime = row["date"]
    temp = float(row.get("temperature_2m_mean", 0.0))
    high = round(temp + 2)
    low = round(temp - 4)

    code = int(row.get("weather_code", 0))
    wtype = _map_code_to_type(code)

    days.append(
      {
        "date": date.strftime("%Y-%m-%d"),
        "day": date.strftime("%a"),
        "type": wtype,
        "high": high,
        "low": low,
        "surface_pressure_mean": float(row.get("surface_pressure_mean", 0.0)),
        "wind_speed_10m_mean": float(row.get("wind_speed_10m_mean", 0.0)),
        "cloudcover_mean": float(row.get("cloudcover_mean", 0.0)),
        "temperature_2m_mean": temp,
        "relative_humidity_2m_mean": float(row.get("relative_humidity_2m_mean", 0.0)),
        "rain_sum": float(row.get("rain_sum", 0.0)),
        "precipitation_hours": float(row.get("precipitation_hours", 0.0)),
        "weather_code": code,
      },
    )
  return days


