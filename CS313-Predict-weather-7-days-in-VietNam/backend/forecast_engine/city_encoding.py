from __future__ import annotations

from functools import lru_cache
from typing import Dict, Tuple

import pandas as pd

from .config import PROCESSED_DATA_PATH


@lru_cache(maxsize=1)
def load_city_latlon_to_code() -> Dict[Tuple[float, float], int]:
  """
  Đọc file processed train_data.csv để lấy mapping
  (latitude, longitude) -> mã city numeric đã dùng khi train model.

  Điều này giúp backend dùng đúng encoding city như lúc train,
  tránh lỗi \"could not convert string to float: 'VN-HN'\".
  """
  if not PROCESSED_DATA_PATH.exists():
    return {}

  df = pd.read_csv(PROCESSED_DATA_PATH, usecols=["city", "latitude", "longitude"])
  df = df.drop_duplicates(subset=["city", "latitude", "longitude"])

  mapping: Dict[Tuple[float, float], int] = {}
  for _, row in df.iterrows():
    try:
      code = int(row["city"])
      lat = float(row["latitude"])
      lon = float(row["longitude"])
    except Exception:  # noqa: BLE001
      continue
    mapping[(lat, lon)] = code

  return mapping

