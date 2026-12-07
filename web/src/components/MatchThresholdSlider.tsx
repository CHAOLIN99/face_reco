import { useId } from 'react';

import {
  MATCH_THRESHOLD_MAX,
  MATCH_THRESHOLD_MIN,
} from '../recognition/constants';

interface MatchThresholdSliderProps {
  value: number;
  onChange: (value: number) => void;
  disabled?: boolean;
}

export function MatchThresholdSlider({
  value,
  onChange,
  disabled = false,
}: MatchThresholdSliderProps) {
  const id = useId();
  return (
    <div className="score-slider">
      <label htmlFor={id}>
        Match threshold (calibrated on LFW):{' '}
        <span className="score-slider-value">{value.toFixed(2)}</span>
      </label>
      <input
        id={id}
        type="range"
        min={MATCH_THRESHOLD_MIN}
        max={MATCH_THRESHOLD_MAX}
        step={0.01}
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(Number(e.target.value))}
        aria-valuemin={MATCH_THRESHOLD_MIN}
        aria-valuemax={MATCH_THRESHOLD_MAX}
        aria-valuenow={value}
        aria-valuetext={value.toFixed(2)}
      />
    </div>
  );
}
