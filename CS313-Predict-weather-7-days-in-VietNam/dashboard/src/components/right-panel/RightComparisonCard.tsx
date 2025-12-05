import React from 'react';

import type { DailyForecast } from '../../VietnamWeatherTypes';

interface RightComparisonCardProps {
  forecast: DailyForecast[];
}

export default function RightComparisonCard(
  props: RightComparisonCardProps,
): JSX.Element {
  const { forecast } = props;

  const today = forecast[0];
  const yesterday = forecast[1] ?? forecast[0];
  const tomorrow = forecast[2] ?? forecast[forecast.length - 1] ?? forecast[0];

  const items = [
    { label: 'Today', day: today },
    { label: 'Yesterday', day: yesterday },
    { label: 'Tomorrow', day: tomorrow },
  ];

  return (
    <section className="vwd-panel vwd-main-compare-card">
      <div className="vwd-panel-header">
        <span className="vwd-panel-title">COMPARISON BY DAY</span>
      </div>

      <div className="vwd-compare-list">
        {items.map((item) => {
          const span = item.day.high - item.day.low || 1;
          const ratio = Math.min(Math.max(span / 20, 0.15), 1);
          const barWidth = 30 + ratio * 60;

          return (
            <div key={item.label} className="vwd-compare-row">
              <div className="vwd-compare-label">{item.label}</div>
              <div className="vwd-compare-bar-container">
                <span className="vwd-compare-temp">
                  {item.day.low}
                  °C
                </span>
                <div className="vwd-compare-bar-bg">
                  <div
                    className="vwd-compare-bar-fill"
                    style={{ width: `${barWidth}%` }}
                  />
                </div>
                <span className="vwd-compare-temp">
                  {item.day.high}
                  °C
                </span>
              </div>
            </div>
          );
        })}
      </div>

      <p className="vwd-compare-note">
        The maximum temperature is lower today than yesterday.
      </p>
    </section>
  );
}

