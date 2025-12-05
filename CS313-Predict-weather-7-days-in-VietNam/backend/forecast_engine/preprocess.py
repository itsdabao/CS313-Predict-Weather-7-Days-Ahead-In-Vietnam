from __future__ import annotations

from typing import Iterable
import logging

import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)


class Preprocess:
  """
  Bản port từ class Preprocess trong notebook Preprocess.ipynb.
  Dùng lại y nguyên pipeline: scale -> xử lý outlier -> datetime features ->
  cyclical encoding -> drop columns -> lag + rolling features.
  """

  def __init__(self, df: pd.DataFrame):
    self.df = df.copy()
    self.cols_not_scale = ["latitude", "longitude", "weather_code", "rain_sum", "precipitation_hours"]
    self.outlier_cols = [
      "temperature_2m_max",
      "temperature_2m_min",
      "temperature_2m_mean",
      "rain_sum",
      "precipitation_hours",
      "sunshine_duration",
      "wind_speed_10m_max",
      "wind_speed_10m_mean",
      "wind_gusts_10m_max",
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
    self.drop_cols = [
      "sunrise",
      "sunset",
      "sunshine_duration",
      "daylight_duration",
      "wind_direction_10m_dominant",
      "shortwave_radiation_sum",
      "temperature_2m_max",
      "temperature_2m_min",
      "wind_speed_10m_max",
      "wind_gusts_10m_max",
      "relative_humidity_2m_max",
      "relative_humidity_2m_min",
      "dewpoint_2m_max",
      "dewpoint_2m_min",
      "month",
      "day",
      "dayofweek",
      "quarter",
      "dayinmonth",
    ]
    self.target_cols = ["rain_sum", "weather_code", "precipitation_hours"]
    self.dynamic_cols = [
      "temperature_2m_mean",
      "relative_humidity_2m_mean",
      "dewpoint_2m_mean",
      "surface_pressure_mean",
      "cloudcover_mean",
      "wind_speed_10m_mean",
    ]

  @staticmethod
  def group_weather_codes(code: int):
    if code in [0, 1, 2, 3]:
      return 0
    if code in [45, 48]:
      return 2
    if code in [51, 53, 55, 61, 63, 65, 80, 81, 82]:
      return 1
    if code in [95, 96, 99]:
      return 3
    return "Other"

  def scale(self, scaler, cols_num: Iterable[str], cols_to_exclude: Iterable[str]):
    cols_num = [c for c in cols_num if c not in cols_to_exclude]
    if scaler is not None and cols_num:
      if hasattr(scaler, "feature_names_in_"):
        ordered_cols = [c for c in scaler.feature_names_in_ if c in cols_num]
      else:
        ordered_cols = cols_num

      if ordered_cols:
        X = self.df[ordered_cols]
        scaled = scaler.transform(X)
        self.df[ordered_cols] = scaled
    return self.df

  def outlier_iqr(self, outlier_cols: Iterable[str]):
    def sliding(data: pd.Series, window_size: int = 7):
      roller = data.rolling(window=window_size, min_periods=1)
      q1 = roller.quantile(0.25)
      q3 = roller.quantile(0.75)
      iqr = q3 - q1
      lower_bound = q1 - 1.5 * iqr
      upper_bound = q3 + 1.5 * iqr
      handled = data.clip(lower=lower_bound, upper=upper_bound)
      return handled

    for col in outlier_cols:
      if col not in self.df.columns:
        continue
      cities = self.df["city"].unique()
      for city in cities:
        mask = self.df["city"] == city
        city_data = self.df.loc[mask, col]
        handled_data = sliding(city_data, window_size=7)
        self.df.loc[mask, col] = handled_data
    return self.df

  def create_datetime_features(self):
    date = pd.to_datetime(self.df["date"])
    self.df["year"] = date.dt.year
    self.df["month"] = date.dt.month
    self.df["day"] = date.dt.day
    self.df["dayofweek"] = date.dt.dayofweek
    self.df["quarter"] = date.dt.quarter
    self.df["dayinmonth"] = date.dt.days_in_month
    return self.df

  def cyclical_encoding(self):
    month_max = 12
    week_day_max = 7
    self.df["month_sin"] = np.sin(2 * np.pi * self.df["month"] / month_max)
    self.df["month_cos"] = np.cos(2 * np.pi * self.df["month"] / month_max)
    self.df["day_sin"] = np.sin(2 * np.pi * self.df["day"] / self.df["dayinmonth"])
    self.df["day_cos"] = np.cos(2 * np.pi * self.df["day"] / self.df["dayinmonth"])
    self.df["dayofweek_sin"] = np.sin(2 * np.pi * self.df["dayofweek"] / week_day_max)
    self.df["dayofweek_cos"] = np.cos(2 * np.pi * self.df["dayofweek"] / week_day_max)
    self.df["quarter_sin"] = np.sin(2 * np.pi * self.df["quarter"] / 4)
    self.df["quarter_cos"] = np.cos(2 * np.pi * self.df["quarter"] / 4)
    return self.df

  def drop_columns(self, cols_drop: Iterable[str]):
    cols_drop = [c for c in cols_drop if c in self.df.columns]
    self.df = self.df.drop(columns=cols_drop)
    return self.df

  def create_lag_features(
    self,
    lags_target: Iterable[int],
    window_rolling_target: Iterable[int],
    lags_dynamic: Iterable[int],
    window_rolling_dynamic: Iterable[int],
  ):
    for lag in lags_target:
      for col in self.target_cols:
        if col not in self.df.columns:
          continue
        self.df[f"{col}_lag_{lag}"] = self.df.groupby("city")[col].shift(lag)

    for window in window_rolling_target:
      for col in self.target_cols:
        if col not in self.df.columns:
          continue
        self.df[f"{col}_rolling_mean_{window}"] = self.df.groupby("city")[col].transform(
          lambda x: x.shift(1).rolling(window, min_periods=1).mean(),
        )

    for lag in lags_dynamic:
      for col in self.dynamic_cols:
        if col not in self.df.columns:
          continue
        self.df[f"{col}_lag_{lag}"] = self.df.groupby("city")[col].shift(lag)

    for window in window_rolling_dynamic:
      for col in self.dynamic_cols:
        if col not in self.df.columns:
          continue
        self.df[f"{col}_rolling_mean_{window}"] = self.df.groupby("city")[col].transform(
          lambda x: x.shift(1).rolling(window, min_periods=1).mean(),
        )
    return self.df

  def preprocess(
    self,
    scaler,
    *,
    handle_outliers: bool = True,
    outlier_temperature: bool = False,
    use_target_rolling: bool = True,
  ):
    self.df["weather_code"] = self.df["weather_code"].apply(self.group_weather_codes)
    cols_num = self.df.select_dtypes(include=["float64", "int64"]).columns
    self.scale(scaler, cols_num, self.cols_not_scale)

    if handle_outliers:
      outlier_cols = list(self.outlier_cols)
      if not outlier_temperature:
        outlier_cols = [c for c in outlier_cols if not c.startswith("temperature_2m_")]
      self.outlier_iqr(outlier_cols)

    self.create_datetime_features()
    self.cyclical_encoding()
    self.drop_columns(self.drop_cols)

    lags_target = [1, 2, 3, 7]
    window_rolling_target = [3, 7] if use_target_rolling else []
    lags_dynamic = [1, 2]
    window_rolling_dynamic = [3]
    self.create_lag_features(lags_target, window_rolling_target, lags_dynamic, window_rolling_dynamic)

    self.df = self.df.dropna().reset_index(drop=True)
    self.df = self.df.sort_values(by=["date", "city"]).reset_index(drop=True)
    logger.info(
      "[preprocess] Completed preprocess: input=%s rows -> output=%s rows, columns=%s",
      len(self.df),
      len(self.df),
      len(self.df.columns),
    )
    return self.df


def preprocess_history(
  raw_df: pd.DataFrame,
  scaler,
  *,
  handle_outliers: bool = True,
  outlier_temperature: bool = False,
  use_target_rolling: bool = True,
) -> pd.DataFrame:
  """
  Hàm tiện ích để dùng trong engine / rolling.
  """
  logger.info("[preprocess] Start preprocess_history: raw shape=%s", raw_df.shape)
  pre = Preprocess(raw_df)
  df = pre.preprocess(
    scaler,
    handle_outliers=handle_outliers,
    outlier_temperature=outlier_temperature,
    use_target_rolling=use_target_rolling,
  )
  logger.info("[preprocess] End preprocess_history: processed shape=%s", df.shape)
  return df
