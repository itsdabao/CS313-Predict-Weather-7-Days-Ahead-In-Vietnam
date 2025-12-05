from __future__ import annotations

from datetime import date, timedelta
import logging

import requests
import pandas as pd

from .config import RAW_DATA_PATH, CityConfig
from .city_encoding import load_city_latlon_to_code

logger = logging.getLogger(__name__)


def fetch_raw_history(city: CityConfig, days: int = 14) -> pd.DataFrame:
  """
  Lấy 14 ngày dữ liệu gần nhất cho 1 thành phố.
  Ưu tiên crawl từ Open-Meteo Archive API; nếu lỗi thì fallback về file CSV local.
  """
  end_date = date.today() - timedelta(days=1)
  start_date = end_date - timedelta(days=days - 1)

  daily_params = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "rain_sum",
    "precipitation_hours",
    "weather_code",
    "sunrise",
    "sunset",
    "sunshine_duration",
    "daylight_duration",
    "wind_speed_10m_max",
    "wind_speed_10m_mean",
    "wind_gusts_10m_max",
    "wind_direction_10m_dominant",
    "shortwave_radiation_sum",
    "relative_humidity_2m_max",
    "relative_humidity_2m_min",
    "relative_humidity_2m_mean",
    "dewpoint_2m_max",
    "dewpoint_2m_min",
    "dewpoint_2m_mean",
    "surface_pressure_mean",
    "cloudcover_mean",
  ]

  try:
    logger.info(
      "[data_source] Fetching history from Open-Meteo for %s (lat=%.4f, lon=%.4f, %s -> %s)",
      city.id,
      city.latitude,
      city.longitude,
      start_date.isoformat(),
      end_date.isoformat(),
    )
    resp = requests.get(
      "https://archive-api.open-meteo.com/v1/archive",
      params={
        "latitude": city.latitude,
        "longitude": city.longitude,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "daily": ",".join(daily_params),
        "timezone": "auto",
      },
      timeout=10,
    )
    resp.raise_for_status()
    payload = resp.json()
    daily = payload.get("daily")
    if not daily:
      raise ValueError("No 'daily' data returned from Open-Meteo")

    df = pd.DataFrame(daily)
    if "time" in df.columns:
      df.rename(columns={"time": "date"}, inplace=True)
    df["date"] = pd.to_datetime(df["date"])

    # Ánh xạ (lat, lon) -> mã city numeric dùng khi train
    city_mapping = load_city_latlon_to_code()
    city_code = city_mapping.get((float(city.latitude), float(city.longitude)))

    df["city"] = city_code if city_code is not None else 0
    df["latitude"] = city.latitude
    df["longitude"] = city.longitude
    df.sort_values("date", inplace=True)
    logger.info("[data_source] Open-Meteo history loaded: %d rows for %s", len(df), city.id)
    return df.reset_index(drop=True)
  except Exception:
    # Fallback: đọc từ file CSV local đã crawl sẵn
    if not RAW_DATA_PATH.exists():
      raise

    df = pd.read_csv(RAW_DATA_PATH, parse_dates=["date"])
    df_city = df[(df["latitude"] == city.latitude) & (df["longitude"] == city.longitude)].copy()
    if df_city.empty:
      raise

    df_city.sort_values("date", inplace=True)

    last_date = df_city["date"].max()
    start_date_local = last_date - timedelta(days=days - 1)
    mask = (df_city["date"] >= start_date_local) & (df_city["date"] <= last_date)
    fallback = df_city.loc[mask].reset_index(drop=True)
    logger.info(
      "[data_source] Fallback to local CSV for %s: %d rows (%s -> %s)",
      city.id,
      len(fallback),
      start_date_local.date(),
      last_date.date(),
    )
    return fallback
