export type WeatherType = 'Sunny' | 'Cloudy' | 'Rainy' | 'Stormy';

export interface DailyForecast {
  day: string;
  date: string;
  type: WeatherType;
  high: number;
  low: number;
  precip: number;
  humidity: number;

  // Các biến chi tiết từ backend (optional để không phá dữ liệu giả ban đầu)
  surface_pressure_mean?: number;
  wind_speed_10m_mean?: number;
  cloudcover_mean?: number;
  temperature_2m_mean?: number;
  relative_humidity_2m_mean?: number;
  rain_sum?: number;
  precipitation_hours?: number;
  weather_code?: number;
}

export interface CityData {
  id: string; // trùng với id trong file vietnam.svg
  name: string;
  region: 'North' | 'Central' | 'South';
  lat: number;
  lon: number;
  forecast: DailyForecast[];
}

export interface GraphPoint {
  x: number;
  y: number;
  value: number;
}
