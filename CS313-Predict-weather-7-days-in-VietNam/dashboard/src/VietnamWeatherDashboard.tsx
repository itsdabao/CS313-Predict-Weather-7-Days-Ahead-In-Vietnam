import React, {
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import {
  Calendar,
  MapPin,
  RefreshCw,
} from 'lucide-react';

import VietnamMapComponent from './vietnam.svg?react';
import './VietnamWeatherDashboard.css';
import type { CityData, DailyForecast, WeatherType } from './VietnamWeatherTypes';
import { CITIES } from './VietnamWeatherData';
import RightForecastCard from './components/right-panel/RightForecastCard';
import RightTemperatureChartCard from './components/right-panel/RightTemperatureChartCard';
import RightPrecipitationTotalCard from './components/right-panel/RightPrecipitationTotalCard';
import RightComparisonCard from './components/right-panel/RightComparisonCard';
import RightDailyVariablesCard from './components/right-panel/RightDailyVariablesCard';

type BackendModelKey = 'xgboost' | 'random_forest' | 'lstm';

// ============================================================================
// Component chính
// ============================================================================

export default function VietnamWeatherDashboard(): JSX.Element {
  const [selectedCityId, setSelectedCityId] = useState<string>('VN-HN');
  const [hoverCityName, setHoverCityName] = useState<string | null>(null);
  const mapWrapperRef = useRef<HTMLDivElement | null>(null);
  const [mapMarkers, setMapMarkers] = useState<Record<string, { x: number; y: number }>>({});

  const selectedCity = useMemo<CityData>(() => {
    const found = CITIES.find((c) => c.id === selectedCityId);
    return found ?? CITIES[0];
  }, [selectedCityId]);

  const [modelKey, setModelKey] = useState<BackendModelKey>('xgboost');
  const [forecastByCity, setForecastByCity] = useState<Record<string, DailyForecast[]>>({});
  const [isLoadingForecast, setIsLoadingForecast] = useState(false);
  const [forecastError, setForecastError] = useState<string | null>(null);

  const currentForecast: DailyForecast[] = useMemo(() => {
    if (forecastByCity[selectedCityId] && forecastByCity[selectedCityId].length > 0) {
      return forecastByCity[selectedCityId];
    }
    return selectedCity.forecast;
  }, [forecastByCity, selectedCityId, selectedCity]);

  const [selectedDayIndex, setSelectedDayIndex] = useState(0);

  const activeDay: DailyForecast | null = useMemo(() => {
    if (!currentForecast.length) return null;
    return currentForecast[selectedDayIndex] ?? currentForecast[0];
  }, [currentForecast, selectedDayIndex]);

  // Gọi backend lấy forecast 7 ngày cho city + model hiện tại
  useEffect(() => {
    let cancelled = false;

    async function fetchForecast() {
      setIsLoadingForecast(true);
      setForecastError(null);

      try {
        const res = await fetch('/api/forecast', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            cityId: selectedCityId,
            model: modelKey,
            horizonDays: 7,
          }),
        });

        if (!res.ok) {
          let message = `Request failed with status ${res.status}`;

          try {
            const data = await res.json();
            if (data && typeof data.detail === 'string') {
              message = data.detail;
            }
          } catch {
            const text = await res.text();
            if (text) {
              message = text;
            }
          }

          throw new Error(message);
        }

        const data = await res.json();
        const backendDays = Array.isArray(data.days) ? data.days : [];

        const mapped: DailyForecast[] = backendDays.map((d: any) => ({
          day: String(d.day ?? ''),
          date: String(d.date ?? ''),
          type: (d.type ?? 'Sunny') as WeatherType,
          high: Number.isFinite(d.high) ? d.high : Number(d.temperature_2m_mean ?? 0) + 2,
          low: Number.isFinite(d.low) ? d.low : Number(d.temperature_2m_mean ?? 0) - 4,
          precip: Number(d.rain_sum ?? d.precipitation_hours ?? 0),
          humidity: Number(d.relative_humidity_2m_mean ?? 0),
          surface_pressure_mean: Number(d.surface_pressure_mean ?? 0),
          wind_speed_10m_mean: Number(d.wind_speed_10m_mean ?? 0),
          cloudcover_mean: Number(d.cloudcover_mean ?? 0),
          temperature_2m_mean: Number(d.temperature_2m_mean ?? d.high ?? 0),
          relative_humidity_2m_mean: Number(d.relative_humidity_2m_mean ?? 0),
          rain_sum: Number(d.rain_sum ?? 0),
          precipitation_hours: Number(d.precipitation_hours ?? 0),
          weather_code: Number.isFinite(d.weather_code) ? d.weather_code : undefined,
        }));

        if (!cancelled && mapped.length > 0) {
          setForecastByCity((prev) => ({
            ...prev,
            [selectedCityId]: mapped,
          }));
          setSelectedDayIndex(0);
        }
      } catch (err) {
        if (!cancelled) {
          setForecastError(err instanceof Error ? err.message : 'Failed to fetch forecast');
        }
      } finally {
        if (!cancelled) {
          setIsLoadingForecast(false);
        }
      }
    }

    fetchForecast();

    return () => {
      cancelled = true;
    };
  }, [selectedCityId, modelKey]);

  // Tính vị trí ngôi sao dựa trên tâm hình học của path trong SVG
  useEffect(() => {
    const wrapper = mapWrapperRef.current;
    if (!wrapper) return;

    const svg = wrapper.querySelector('svg');
    if (!(svg instanceof SVGSVGElement)) return;

    // Căn lại viewBox của SVG theo nội dung thực tế
    // để giảm khoảng trống thừa trên/dưới bản đồ.
    if (!svg.dataset.viewBoxAdjusted) {
      try {
        const contentBBox = svg.getBBox();
        if (contentBBox.width && contentBBox.height) {
          const padding = 4;
          const minX = contentBBox.x - padding;
          const minY = contentBBox.y - padding;
          const width = contentBBox.width + padding * 2;
          const height = contentBBox.height + padding * 2;

          svg.setAttribute('viewBox', `${minX} ${minY} ${width} ${height}`);
          svg.setAttribute('preserveAspectRatio', 'xMidYMid meet');
          svg.dataset.viewBoxAdjusted = 'true';
        }
      } catch {
        // bỏ qua nếu trình duyệt không cho getBBox
      }
    }

    const svgRect = svg.getBoundingClientRect();
    const wrapperRect = wrapper.getBoundingClientRect();
    if (!svgRect.width || !svgRect.height || !wrapperRect.width || !wrapperRect.height) return;

    const next: Record<string, { x: number; y: number }> = {};

    CITIES.forEach((city) => {
      const region = svg.querySelector<SVGGraphicsElement>(`#${city.id}`);
      if (!region) return;

      const bbox = region.getBBox();
      let cxSvg = bbox.x + bbox.width / 2;
      let cySvg = bbox.y + bbox.height / 2;

      const geometry = region as unknown as {
        isPointInFill?: (point: DOMPoint | SVGPoint) => boolean;
      };

      if (geometry.isPointInFill) {
        const samples: { x: number; y: number }[] = [];
        const cols = 8;
        const rows = 8;

        const yStart = city.id === 'VN-43' ? bbox.y : bbox.y;
        const yEnd = city.id === 'VN-43' ? bbox.y + bbox.height * 0.7 : bbox.y + bbox.height;

        for (let i = 0; i < cols; i += 1) {
          for (let j = 0; j < rows; j += 1) {
            const xSample = bbox.x + ((i + 0.5) / cols) * bbox.width;
            const ySample = yStart + ((j + 0.5) / rows) * (yEnd - yStart);

            const samplePoint = svg.createSVGPoint();
            samplePoint.x = xSample;
            samplePoint.y = ySample;

            if (geometry.isPointInFill(samplePoint)) {
              samples.push({ x: xSample, y: ySample });
            }
          }
        }

        if (samples.length > 0) {
          const sum = samples.reduce(
            (acc, p) => ({ x: acc.x + p.x, y: acc.y + p.y }),
            { x: 0, y: 0 },
          );
          cxSvg = sum.x / samples.length;
          cySvg = sum.y / samples.length;
        }
      }

      const pt = svg.createSVGPoint();
      pt.x = cxSvg;
      pt.y = cySvg;
      const ctm = svg.getScreenCTM();
      if (!ctm) return;
      const screenPoint = pt.matrixTransform(ctm);

      const xPx = screenPoint.x - wrapperRect.left;
      const yPx = screenPoint.y - wrapperRect.top;

      const xPct = (xPx / wrapperRect.width) * 100;
      const yPct = (yPx / wrapperRect.height) * 100;

      next[city.id] = {
        x: xPct,
        y: yPct,
      };
    });

    setMapMarkers(next);
  }, [selectedCityId]);

  // Xử lý bản đồ SVG
  const handleMapClick = (e: React.MouseEvent<SVGSVGElement>) => {
    const target = e.target as SVGElement;
    const id = target.id || target.closest('path')?.id || target.closest('g')?.id;

    if (!id) return;

    const city = CITIES.find((c) => c.id === id);
    if (city) {
      setSelectedCityId(city.id);
    }
  };

  const handleMapMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const target = e.target as SVGElement;
    const id = target.id || target.closest('path')?.id || target.closest('g')?.id;

    if (!id) {
      setHoverCityName(null);
      return;
    }

    const city = CITIES.find((c) => c.id === id);
    setHoverCityName(city ? city.name : null);
  };

  const baseMapStyles = `
    .vwd-map-svg path {
      fill: #c7e3ff;
      stroke: #ffffff;
      stroke-width: 0.8;
      transition: all 0.2s ease;
      cursor: pointer;
    }
  `;

  const dynamicMapStyles = useMemo(() => {
    return (
      baseMapStyles +
      CITIES.map((city) => {
        const isSelected = city.id === selectedCityId;
        const highlight = '#2563eb';
        return `
          #${city.id} {
            fill: ${isSelected ? highlight : '#9ec5ff'};
            stroke-width: ${isSelected ? 1.4 : 0.8};
          }
          #${city.id}:hover {
            fill: ${highlight};
            filter: drop-shadow(0 0 4px rgba(37,99,235,0.8));
          }
        `;
      }).join(' ')
    );
  }, [selectedCityId]);

  return (
    <div className="vwd-root">
      {/* Cột trái: chỉ bản đồ Việt Nam */}
      <aside className="vwd-sidebar">
        {/* Bản đồ Việt Nam */}
        <section className="vwd-panel vwd-panel-map">
          <div className="vwd-map-header">
            <span className="vwd-map-title">VIETNAM MAP</span>
          </div>

          <div className="vwd-map-wrapper" ref={mapWrapperRef}>
            {hoverCityName && (
              <div className="vwd-map-tooltip">
                <span>{hoverCityName}</span>
              </div>
            )}

            <style>{dynamicMapStyles}</style>

            <VietnamMapComponent
              className="vwd-map-svg"
              onClick={handleMapClick}
              onMouseMove={handleMapMove}
              onMouseLeave={() => setHoverCityName(null)}
            />

            <div className="vwd-map-markers">
              {CITIES.map((city) => {
                const marker = mapMarkers[city.id];
                if (!marker) return null;
                const isSelected = city.id === selectedCityId;
                return (
                  <button
                    key={city.id}
                    type="button"
                    className={`vwd-map-marker ${isSelected ? 'vwd-map-marker-selected' : ''}`}
                    style={{ left: `${marker.x}%`, top: `${marker.y}%` }}
                    onClick={() => setSelectedCityId(city.id)}
                  >
                    <svg
                      viewBox="0 0 24 24"
                      className="vwd-map-marker-star"
                      aria-hidden="true"
                    >
                      <polygon points="12,2 15,8.5 22,9.3 17,13.8 18.4,20.8 12,17.2 5.6,20.8 7,13.8 2,9.3 9,8.5" />
                    </svg>
                  </button>
                );
              })}
            </div>

            <div className="vwd-map-selected-city">
              <div className="vwd-map-selected-pin" />
              <div className="vwd-map-selected-label">
                <div className="vwd-map-selected-name">{selectedCity.name}</div>
                <div className="vwd-map-selected-region">
                  <MapPin size={12} /> {selectedCity.region}
                </div>
              </div>
            </div>
          </div>
        </section>
      </aside>

      {/* Cột phải: dashboard chính */}
      <main className="vwd-main">
        <header className="vwd-main-header">
          <div className="vwd-hero-left">
            <div className="vwd-hero-circle" />
            <div>
              <div className="vwd-hero-condition">
                {activeDay ? `${activeDay.type}, ${activeDay.high}°C` : 'Loading forecast...'}
              </div>
              <div className="vwd-main-subtitle">
                <MapPin size={14} />
                <span>
                  {selectedCity.name}
                  ,
                  {' '}
                  {selectedCity.region}
                  {' '}
                  Vietnam
                </span>
              </div>
            </div>
          </div>

          <div className="vwd-main-controls">
            <div className="vwd-model-toggle">
              <button
                type="button"
                className={`vwd-model-toggle-btn ${modelKey === 'xgboost' ? 'vwd-model-toggle-btn-active' : ''}`}
                onClick={() => setModelKey('xgboost')}
              >
                XGBoost
              </button>
              <button
                type="button"
                className={`vwd-model-toggle-btn ${modelKey === 'random_forest' ? 'vwd-model-toggle-btn-active' : ''}`}
                onClick={() => setModelKey('random_forest')}
              >
                Random Forest
              </button>
              <button
                type="button"
                className={`vwd-model-toggle-btn ${modelKey === 'lstm' ? 'vwd-model-toggle-btn-active' : ''}`}
                onClick={() => setModelKey('lstm')}
              >
                LSTM
              </button>
            </div>
            <div className="vwd-day-selector">
              {currentForecast.map((d, idx) => (
                <button
                  key={d.date}
                  type="button"
                  className={`vwd-day-selector-item ${idx === selectedDayIndex ? 'vwd-day-selector-item-active' : ''}`}
                  onClick={() => setSelectedDayIndex(idx)}
                >
                  <span className="vwd-day-selector-label">{d.day.slice(0, 3)}</span>
                  <span className="vwd-day-selector-number">{idx + 1}</span>
                </button>
              ))}
            </div>
          </div>
        </header>

        <section className="vwd-forecast-section">
          <div className="vwd-main-row-top">
            <RightForecastCard forecast={currentForecast} />
            <RightPrecipitationTotalCard forecast={currentForecast} />
            <RightComparisonCard forecast={currentForecast} />
          </div>

          <div className="vwd-main-row-bottom">
            <RightTemperatureChartCard forecast={currentForecast} />
            {activeDay && <RightDailyVariablesCard day={activeDay} />}
          </div>

          {isLoadingForecast && (
            <div className="vwd-forecast-status">Loading forecast...</div>
          )}
          {!isLoadingForecast && forecastError && (
            <div className="vwd-forecast-status vwd-forecast-status-error">
              {forecastError}
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
