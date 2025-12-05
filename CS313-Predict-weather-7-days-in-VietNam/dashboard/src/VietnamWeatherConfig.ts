import type { ComponentType } from 'react';
import {
  Cloud,
  CloudLightning,
  CloudRain,
  Sun,
} from 'lucide-react';

import type { WeatherType } from './VietnamWeatherTypes';

export const WEATHER_COLORS: Record<WeatherType, string> = {
  Sunny: '#FACC15',
  Cloudy: '#E5E7EB',
  Rainy: '#38BDF8',
  Stormy: '#6366F1',
};

export const WEATHER_ICONS: Record<WeatherType, ComponentType<{ size?: number; color?: string }>> = {
  Sunny: Sun,
  Cloudy: Cloud,
  Rainy: CloudRain,
  Stormy: CloudLightning,
};
