import React from 'react';

import type { DailyForecast } from '../../VietnamWeatherTypes';

interface RightDailyVariablesCardProps {
  day: DailyForecast;
}

const PREDICT_VARIABLES = [
  { key: 'surface_pressure_mean', label: 'Surface pressure', unit: 'hPa' },
  { key: 'wind_speed_10m_mean', label: 'Wind speed 10m', unit: 'm/s' },
  { key: 'cloudcover_mean', label: 'Cloud cover', unit: '%' },
  { key: 'temperature_2m_mean', label: 'Temperature 2m', unit: '°C' },
  { key: 'relative_humidity_2m_mean', label: 'Relative humidity 2m', unit: '%' },
  { key: 'rain_sum', label: 'Rain sum', unit: 'mm' },
  { key: 'precipitation_hours', label: 'Precipitation hours', unit: 'h' },
  { key: 'weather_code', label: 'Weather code', unit: '' },
] as const;

type PredictKey = (typeof PREDICT_VARIABLES)[number]['key'];

const WEATHER_CODE_MAP: Record<string, number> = {
  Sunny: 0,
  Cloudy: 1,
  Rainy: 2,
  Stormy: 3,
};

const getVariableValue = (key: PredictKey, day: DailyForecast): number => {
  switch (key) {
    case 'surface_pressure_mean':
      if (typeof day.surface_pressure_mean === 'number' && Number.isFinite(day.surface_pressure_mean)) {
        return day.surface_pressure_mean;
      }
      return Math.round(1005 + (day.high - day.low) * 1.8);
    case 'wind_speed_10m_mean':
      if (typeof day.wind_speed_10m_mean === 'number' && Number.isFinite(day.wind_speed_10m_mean)) {
        return day.wind_speed_10m_mean;
      }
      return Math.round(4 + (100 - day.humidity) / 15);
    case 'cloudcover_mean':
      if (typeof day.cloudcover_mean === 'number' && Number.isFinite(day.cloudcover_mean)) {
        return day.cloudcover_mean;
      }
      return Math.round(30 + day.precip / 2);
    case 'temperature_2m_mean':
      if (typeof day.temperature_2m_mean === 'number' && Number.isFinite(day.temperature_2m_mean)) {
        return day.temperature_2m_mean;
      }
      return day.high;
    case 'relative_humidity_2m_mean':
      if (
        typeof day.relative_humidity_2m_mean === 'number' &&
        Number.isFinite(day.relative_humidity_2m_mean)
      ) {
        return day.relative_humidity_2m_mean;
      }
      return day.humidity;
    case 'rain_sum':
      if (typeof day.rain_sum === 'number' && Number.isFinite(day.rain_sum)) {
        return day.rain_sum;
      }
      return day.precip;
    case 'precipitation_hours':
      if (
        typeof day.precipitation_hours === 'number' &&
        Number.isFinite(day.precipitation_hours)
      ) {
        return day.precipitation_hours;
      }
      return Math.round(day.precip / 10);
    case 'weather_code':
      if (typeof day.weather_code === 'number' && Number.isFinite(day.weather_code)) {
        return day.weather_code;
      }
      return WEATHER_CODE_MAP[day.type] ?? 0;
    default:
      return 0;
  }
};

const getBarRatio = (key: PredictKey, value: number): number => {
  let max = 100;
  if (key === 'surface_pressure_mean') max = 1030;
  if (key === 'wind_speed_10m_mean') max = 20;
  if (key === 'precipitation_hours') max = 12;
  if (key === 'weather_code') max = 5;

  const ratio = value / max;
  return Math.min(Math.max(ratio, 0.05), 1);
};

export default function RightDailyVariablesCard(
  props: RightDailyVariablesCardProps,
): JSX.Element {
  const { day } = props;

  return (
    <section className="vwd-panel vwd-main-variables-today-card">
      <div className="vwd-panel-header">
        <span className="vwd-panel-title">PREDICTION VARIABLES TODAY</span>
      </div>

      <div className="vwd-variables-today-list">
        {PREDICT_VARIABLES.map((v) => {
          const value = getVariableValue(v.key, day);
          const barRatio = getBarRatio(v.key, value);
          const barWidth = 20 + barRatio * 80;

          return (
            <div key={v.key} className="vwd-variable-today-row">
              <div className="vwd-variable-today-label">{v.label}</div>
              <div className="vwd-variable-today-bar">
                <div className="vwd-variable-today-bar-bg">
                  <div
                    className="vwd-variable-today-bar-fill"
                    style={{ width: `${barWidth}%` }}
                  />
                </div>
                <div className="vwd-variable-today-value">
                  {Math.round(value)}
                  {v.unit}
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
