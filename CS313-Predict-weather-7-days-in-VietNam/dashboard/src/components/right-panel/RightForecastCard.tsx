import React, { useMemo } from 'react';

import type { DailyForecast } from '../../VietnamWeatherTypes';
import { WEATHER_COLORS, WEATHER_ICONS } from '../../VietnamWeatherConfig';

interface RightForecastCardProps {
  forecast: DailyForecast[];
}

export default function RightForecastCard(
  props: RightForecastCardProps,
): JSX.Element {
  const { forecast } = props;

  const [minTemp, maxTemp] = useMemo(() => {
    if (!forecast.length) return [0, 1];

    const lows = forecast.map((d) => d.low);
    const highs = forecast.map((d) => d.high);

    let minVal = Math.min(...lows);
    let maxVal = Math.max(...highs);

    if (minVal === maxVal) {
      minVal -= 1;
      maxVal += 1;
    }

    const padding = 1;
    return [minVal - padding, maxVal + padding];
  }, [forecast]);

  const range = maxTemp - minTemp || 1;

  return (
    <section className="vwd-panel vwd-main-forecast-card">
      <div className="vwd-panel-header">
        <span className="vwd-panel-title">7-DAY FORECAST</span>
      </div>

      <div className="vwd-forecast-list">
        {forecast.map((day) => {
          const Icon = WEATHER_ICONS[day.type];
          const color = WEATHER_COLORS[day.type];

          const ratio = Math.min(Math.max((day.high - minTemp) / range, 0), 1);
          const barWidth = 30 + ratio * 70;

          return (
            <div key={day.date} className="vwd-forecast-row">
              <div className="vwd-forecast-row-main">
                <div className="vwd-forecast-row-day">
                  <Icon size={14} color={color} />
                  <span>{day.day}</span>
                </div>
                <div className="vwd-forecast-row-date">{day.date}</div>
              </div>

              <div className="vwd-forecast-row-bar">
                <div className="vwd-forecast-row-bar-bg">
                  <div
                    className="vwd-forecast-row-bar-fill"
                    style={{ width: `${barWidth}%` }}
                  />
                </div>
                <div className="vwd-forecast-row-temps">
                  <span>
                    {day.high}
                    °C
                  </span>
                  <span>
                    {day.low}
                    °C
                  </span>
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}

