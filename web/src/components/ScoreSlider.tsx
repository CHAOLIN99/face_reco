import { useId } from 'react';

import {
  SCORE_THRESHOLD_MAX,
  SCORE_THRESHOLD_MIN,
} from '../detection/constants';

interface ScoreSliderProps {
  value: number;
  onChange: (value: number) => void;
  disabled?: boolean;
}

export function ScoreSlider({ value, onChange, disabled = false }: ScoreSliderProps) {
  const id = useId();
  return (
    <div className="score-slider">
      <label htmlFor={id}>
        Detector score threshold:{' '}
        <span className="score-slider-value">{value.toFixed(2)}</span>
      </label>
      <input
        id={id}
        type="range"
        min={SCORE_THRESHOLD_MIN}
        max={SCORE_THRESHOLD_MAX}
        step={0.01}
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(Number(e.target.value))}
        aria-valuemin={SCORE_THRESHOLD_MIN}
        aria-valuemax={SCORE_THRESHOLD_MAX}
        aria-valuenow={value}
        aria-valuetext={value.toFixed(2)}
      />
    </div>
  );
}