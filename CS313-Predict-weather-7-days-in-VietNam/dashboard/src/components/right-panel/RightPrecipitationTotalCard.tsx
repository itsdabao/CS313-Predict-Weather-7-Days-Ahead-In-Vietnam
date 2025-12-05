import React from 'react';

import type { DailyForecast } from '../../VietnamWeatherTypes';

interface RightPrecipitationTotalCardProps {
  forecast: DailyForecast[];
}

export default function RightPrecipitationTotalCard(
  props: RightPrecipitationTotalCardProps,
): JSX.Element {
  const { forecast } = props;

  const today = forecast[0];
  const tomorrow = forecast[1] ?? forecast[0];
  const weekTotal = forecast.reduce((sum, d) => sum + d.precip, 0);

  const sections = [
    {
      label: 'LAST 24 HOURS',
      description: today.precip > 0 ? 'Rain' : 'Dry',
      value: `${Math.round(today.precip)} mm`,
    },
    {
      label: 'NEXT 24 HOURS',
      description: 'Precipitation',
      value: `${Math.round(tomorrow.precip)} mm`,
    },
    {
      label: 'NEXT WEEK',
      description: 'Rain',
      value: `${Math.round(weekTotal)} mm`,
    },
  ];

  return (
    <section className="vwd-panel vwd-main-precip-card">
      <div className="vwd-panel-header">
        <span className="vwd-panel-title">PRECIPITATION TOTAL</span>
      </div>

      <div className="vwd-precip-total-list">
        {sections.map((s) => (
          <div key={s.label} className="vwd-precip-total-row">
            <div className="vwd-precip-total-text">
              <div className="vwd-precip-total-label">{s.label}</div>
              <div className="vwd-precip-total-desc">{s.description}</div>
            </div>
            <div className="vwd-precip-total-value">{s.value}</div>
          </div>
        ))}
      </div>
    </section>
  );
}
