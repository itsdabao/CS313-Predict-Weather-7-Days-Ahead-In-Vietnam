from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class CityConfig:
  id: str
  name: str
  region: str
  latitude: float
  longitude: float


CITY_REGISTRY: dict[str, CityConfig] = {
  "VN-HN": CityConfig("VN-HN", "Hanoi", "North", 21.0278, 105.8342),
  "VN-69": CityConfig("VN-69", "Thai Nguyen", "North", 21.5671, 105.8252),
  "VN-70": CityConfig("VN-70", "Vinh Phuc", "North", 21.3609, 105.5474),
  "VN-13": CityConfig("VN-13", "Quang Ninh", "North", 21.0064, 107.2925),
  "VN-DN": CityConfig("VN-DN", "Da Nang", "Central", 16.0544, 108.2022),
  "VN-26": CityConfig("VN-26", "Hue", "Central", 16.4637, 107.5909),
  "VN-27": CityConfig("VN-27", "Quang Nam", "Central", 15.5394, 108.0191),
  "VN-34": CityConfig("VN-34", "Khanh Hoa", "Central", 12.2585, 109.0526),
  "VN-SG": CityConfig("VN-SG", "Ho Chi Minh", "South", 10.7769, 106.7009),
  "VN-39": CityConfig("VN-39", "Dong Nai", "South", 10.9465, 106.834),
  "VN-43": CityConfig("VN-43", "Ba Ria Vung Tau", "South", 10.5417, 107.2429),
  "VN-41": CityConfig("VN-41", "Long An", "South", 10.5336, 106.411),
}

RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "vietnam_weather_2023_complete.csv"
PROCESSED_DATA_PATH = ROOT_DIR / "data" / "processed" / "data_processed.csv"

MODELS_ROOT = ROOT_DIR / "models"

MODEL_PATHS = {
  "xgboost": {
    "temperature_2m_mean": MODELS_ROOT / "xgboost" / "temperature_2m_mean_model.pkl",
    "surface_pressure_mean": MODELS_ROOT / "xgboost" / "surface_pressure_mean_model.pkl",
    "wind_speed_10m_mean": MODELS_ROOT / "xgboost" / "wind_speed_10m_mean_model.pkl",
    "cloudcover_mean": MODELS_ROOT / "xgboost" / "cloudcover_mean_model.pkl",
    "relative_humidity_2m_mean": MODELS_ROOT / "xgboost" / "relative_humidity_2m_mean_model.pkl",
    "rain_sum": MODELS_ROOT / "xgboost" / "rain_sum_model.pkl",
    "precipitation_hours": MODELS_ROOT / "xgboost" / "precipitation_hours_model.pkl",
    "weather_code": MODELS_ROOT / "xgboost" / "weather_code_model.pkl",
  },
  "random_forest": {
    "temperature_2m_mean": MODELS_ROOT / "RandomForest" / "temperature_2m_mean_model.pkl",
    "surface_pressure_mean": MODELS_ROOT / "RandomForest" / "surface_pressure_mean_model.pkl",
    "wind_speed_10m_mean": MODELS_ROOT / "RandomForest" / "wind_speed_10m_mean_model.pkl",
    "cloudcover_mean": MODELS_ROOT / "RandomForest" / "cloudcover_mean_model.pkl",
    "relative_humidity_2m_mean": MODELS_ROOT / "RandomForest" / "relative_humidity_2m_mean_model.pkl",
    "rain_sum": MODELS_ROOT / "RandomForest" / "rain_sum_model.pkl",
    "precipitation_hours": MODELS_ROOT / "RandomForest" / "precipitation_hours_model.pkl",
    "weather_code": MODELS_ROOT / "RandomForest" / "weather_code_model.pkl",
  },
  "lstm": {
    "sequence": MODELS_ROOT / "rnn_recursive" / "lstm_recursive_8_features.keras",
    "scaler_X": MODELS_ROOT / "rnn_recursive" / "scaler_X_lstm_recursive_8_features.pkl",
    "scaler_y": MODELS_ROOT / "rnn_recursive" / "scaler_y_lstm_recursive_8_features.pkl",
  },
}

SCALER_PATH = MODELS_ROOT / "scaler" / "robust_scaler.pkl"

