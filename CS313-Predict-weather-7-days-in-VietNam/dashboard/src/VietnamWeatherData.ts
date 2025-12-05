import type { CityData, DailyForecast, WeatherType } from './VietnamWeatherTypes';

// ============================================================================
// Tạo dữ liệu giả
// ============================================================================

const monthNames = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const dayNames = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];

const formatShortDate = (offset: number): { day: string; date: string } => {
  const d = new Date();
  d.setDate(d.getDate() + offset);
  const day = dayNames[d.getDay() === 0 ? 6 : d.getDay() - 1]; // JS: 0=Sun
  const date = `${monthNames[d.getMonth()]} ${d.getDate()}`;
  return { day, date };
};

const generateForecast = (base: number, pattern: WeatherType): DailyForecast[] => {
  return Array.from({ length: 7 }, (_, i) => {
    const { day, date } = formatShortDate(i);

    // offset cố định theo vị trí trong tuần, không dùng random
    const offset = i - 3; // từ -3 đến +3
    const high = base + offset;
    const low = base - 6 + Math.sign(offset) * 2;

    const type: WeatherType = pattern;
    const absOffset = Math.abs(offset);

    const precip =
      type === 'Sunny'
        ? 5 + absOffset * 3
        : 40 + absOffset * 5;

    const humidity = 60 + absOffset * 4;

    return {
      day,
      date,
      type,
      high,
      low,
      precip,
      humidity,
    };
  });
};

// Tọa độ địa lý (lat, lon) dùng chung với phần backend
// mapsvg:geoViewBox="102.143498 23.393563 109.460943 8.562136"
const MAP_GEO_BOUNDS = {
  lonMin: 102.143498,
  latMax: 23.393563,
  lonMax: 109.460943,
  latMin: 8.562136,
} as const;

const projectLatLonToPercent = (lat: number, lon: number): { x: number; y: number } => {
  const { lonMin, lonMax, latMin, latMax } = MAP_GEO_BOUNDS;
  const x = ((lon - lonMin) / (lonMax - lonMin)) * 100;
  const y = ((latMax - lat) / (latMax - latMin)) * 100;
  return { x, y };
};

export const CITIES: CityData[] = [
  // Miền Bắc
  {
    id: 'VN-HN',
    name: 'Hanoi',
    region: 'North',
    lat: 21.0278,
    lon: 105.8342,
    forecast: generateForecast(33, 'Sunny'),
  },
  {
    id: 'VN-69',
    name: 'Thai Nguyen',
    region: 'North',
    lat: 21.5671,
    lon: 105.8252,
    forecast: generateForecast(31, 'Cloudy'),
  },
  {
    id: 'VN-70',
    name: 'Vinh Phuc',
    region: 'North',
    lat: 21.3609,
    lon: 105.5474,
    forecast: generateForecast(32, 'Cloudy'),
  },
  {
    id: 'VN-13',
    name: 'Quang Ninh',
    region: 'North',
    lat: 21.0064,
    lon: 107.2925,
    forecast: generateForecast(30, 'Sunny'),
  },

  // Miền Trung
  {
    id: 'VN-DN',
    name: 'Da Nang',
    region: 'Central',
    lat: 16.0544,
    lon: 108.2022,
    forecast: generateForecast(33, 'Sunny'),
  },
  {
    id: 'VN-26',
    name: 'Hue',
    region: 'Central',
    lat: 16.4637,
    lon: 107.5909,
    forecast: generateForecast(32, 'Cloudy'),
  },
  {
    id: 'VN-27',
    name: 'Quang Nam',
    region: 'Central',
    lat: 15.5394,
    lon: 108.0191,
    forecast: generateForecast(32, 'Sunny'),
  },
  {
    id: 'VN-34',
    name: 'Khanh Hoa',
    region: 'Central',
    lat: 12.2585,
    lon: 109.0526,
    forecast: generateForecast(31, 'Sunny'),
  },

  // Miền Nam
  {
    id: 'VN-SG',
    name: 'Ho Chi Minh',
    region: 'South',
    lat: 10.7769,
    lon: 106.7009,
    forecast: generateForecast(33, 'Rainy'),
  },
  {
    id: 'VN-39',
    name: 'Dong Nai',
    region: 'South',
    lat: 10.9465,
    lon: 106.834,
    forecast: generateForecast(32, 'Cloudy'),
  },
  {
    id: 'VN-43',
    name: 'Ba Ria Vung Tau',
    region: 'South',
    lat: 10.5417,
    lon: 107.2429,
    forecast: generateForecast(31, 'Sunny'),
  },
  {
    id: 'VN-41',
    name: 'Long An',
    region: 'South',
    lat: 10.5336,
    lon: 106.411,
    forecast: generateForecast(31, 'Rainy'),
  },
];
