import React, {
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';

import type { DailyForecast, GraphPoint } from '../../VietnamWeatherTypes';

interface RightTemperatureChartCardProps {
  forecast: DailyForecast[];
}

export default function RightTemperatureChartCard(
  props: RightTemperatureChartCardProps,
): JSX.Element {
  const { forecast } = props;

  const wrapperRef = useRef<HTMLDivElement | null>(null);
  const [size, setSize] = useState<{ width: number; height: number }>({
    width: 0,
    height: 0,
  });

  useEffect(() => {
    const measure = () => {
      const el = wrapperRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      if (!rect.width || !rect.height) return;

      setSize((prev) => {
        if (prev.width === rect.width && prev.height === rect.height) {
          return prev;
        }
        return { width: rect.width, height: rect.height };
      });
    };

    measure();
    window.addEventListener('resize', measure);
    return () => window.removeEventListener('resize', measure);
  }, []);

  const hasSize = size.width > 0 && size.height > 0;

  const marginLeft = 40;
  const marginRight = 16;
  const marginTop = 30;
  const marginBottom = 26;

  const chartWidth = Math.max(size.width - marginLeft - marginRight, 1);
  const chartHeight = Math.max(size.height - marginTop - marginBottom, 1);

  const [chartMin, chartMax] = useMemo(() => {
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

  const valueToY = (value: number): number => {
    if (chartMax === chartMin) {
      return marginTop + chartHeight / 2;
    }

    const ratio = (value - chartMin) / (chartMax - chartMin);
    const clamped = Math.min(Math.max(ratio, 0), 1);
    const bottom = marginTop + chartHeight;
    return bottom - clamped * chartHeight;
  };

  const getGraphData = (): GraphPoint[] => {
    const count = forecast.length || 1;
    const step = chartWidth / count;

    return forecast.map((d, i) => {
      const x = marginLeft + step * (i + 0.5);
      const y = valueToY(d.high);
      return { x, y, value: d.high };
    });
  };

  const highPoints = getGraphData();

  const buildPath = (points: GraphPoint[]): string => {
    if (points.length === 0) return '';

    let d = `M ${points[0].x} ${points[0].y}`;

    for (let i = 0; i < points.length - 1; i += 1) {
      const current = points[i];
      const next = points[i + 1];
      const midX = (current.x + next.x) / 2;
      const midY = (current.y + next.y) / 2;

      d += ` Q ${current.x} ${current.y} ${midX} ${midY}`;
    }

    const last = points[points.length - 1];
    d += ` T ${last.x} ${last.y}`;

    return d;
  };

  const axisTicks = useMemo(() => {
    if (chartMax === chartMin) {
      return [
        { label: `${Math.round(chartMin)}°C`, y: valueToY(chartMin) },
      ];
    }

    const step = 3;
    const minTick = Math.floor(chartMin / step) * step;
    const maxTick = Math.ceil(chartMax / step) * step;

    const ticks: { label: string; y: number }[] = [];
    for (let v = minTick; v <= maxTick; v += step) {
      ticks.push({
        label: `${v}°C`,
        y: valueToY(v),
      });
    }
    return ticks;
  }, [chartMin, chartMax]);

  return (
    <section className="vwd-panel vwd-main-chart-card">
      <div className="vwd-panel-header">
        <span className="vwd-panel-title">TEMPERATURES THIS WEEK</span>
      </div>

      <div className="vwd-chart-overlay" ref={wrapperRef}>
        {hasSize && (
        <svg
          width={size.width}
          height={size.height}
          viewBox={`0 0 ${size.width} ${size.height}`}
        >
          <defs>
            <linearGradient id="vwd-temp-grad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#facc15" stopOpacity="0.5" />
              <stop offset="100%" stopColor="#facc15" stopOpacity="0" />
            </linearGradient>
          </defs>

          {/* trục y (nhiệt độ) và trục x (ngày) */}
          <g>
            {axisTicks.map((tick) => (
              <g key={tick.label}>
                <line
                  x1={marginLeft}
                  x2={size.width - marginRight}
                  y1={tick.y}
                  y2={tick.y}
                  stroke="#e5e7eb"
                  strokeWidth={0.3}
                  vectorEffect="non-scaling-stroke"
                />
                <text
                  x={yAxisLabelX}
                  y={tick.y}
                  textAnchor="start"
                  dominantBaseline="middle"
                  className="vwd-chart-axis-label-y"
                >
                  {tick.label}
                </text>
              </g>
            ))}
          </g>

          <g>
            {forecast.map((d, i) => {
              const count = forecast.length || 1;
              const step = chartWidth / count;
              const x = marginLeft + step * (i + 0.5);
              return (
                <text
                  // eslint-disable-next-line react/no-array-index-key
                  key={i}
                  x={x}
                  y={size.height - 6}
                  textAnchor="middle"
                  className="vwd-chart-axis-label-x"
                >
                  {d.day.slice(0, 3)}
                </text>
              );
            })}
          </g>

          {highPoints.length > 1 && (
            <path
              d={`${buildPath(highPoints)} L ${highPoints[highPoints.length - 1].x} ${marginTop + chartHeight} L ${highPoints[0].x} ${marginTop + chartHeight} Z`}
              fill="url(#vwd-temp-grad)"
              stroke="none"
            />
          )}

          <path
            d={buildPath(highPoints)}
            fill="none"
            stroke="#fde047"
            strokeWidth={1.5}
            vectorEffect="non-scaling-stroke"
          />

          {highPoints.map((p, i) => (
            <g key={`h-${i}`}>
              <circle
                cx={p.x}
                cy={p.y}
                r={3}
                fill="#ffffff"
                stroke="#facc15"
                strokeWidth={1}
                vectorEffect="non-scaling-stroke"
              />
            </g>
          ))}
        </svg>
        )}
      </div>
    </section>
  );
}
  // Vị trí x cố định cho nhãn trục Y để luôn cách biên trái 1 khoảng
  const yAxisLabelX = 28;
