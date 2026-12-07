import type { FaceDetection } from '../detection/types';
import { faceKey } from '../recognition/selectFaces';

export interface FaceLabel {
  label: string;
  /** Cosine similarity when matched/Unknown; omitted for status labels like too-small. */
  score?: number;
}

interface FaceOverlayProps {
  imageUrl: string;
  imageWidth: number;
  imageHeight: number;
  faces: readonly FaceDetection[];
  /** Optional recognition labels keyed like faceKey(face). */
  labelsByKey?: ReadonlyMap<string, FaceLabel>;
}

export function FaceOverlay({
  imageUrl,
  imageWidth,
  imageHeight,
  faces,
  labelsByKey,
}: FaceOverlayProps) {
  const fontSize = Math.max(12, Math.min(imageWidth, imageHeight) * 0.025);

  return (
    <div className="face-preview">
      <img
        src={imageUrl}
        alt="Uploaded image with face detection overlay"
        width={imageWidth}
        height={imageHeight}
        className="face-preview-image"
      />
      <svg
        className="face-preview-overlay"
        viewBox={`0 0 ${imageWidth} ${imageHeight}`}
        role="img"
        aria-label={
          faces.length === 0
            ? 'No faces outlined'
            : `${faces.length} face${faces.length === 1 ? '' : 's'} outlined`
        }
      >
        {faces.map((face) => {
          const key = faceKey(face);
          const label = labelsByKey?.get(key);
          return (
            <g key={key}>
              <rect
                x={face.box.x}
                y={face.box.y}
                width={face.box.width}
                height={face.box.height}
                className="face-box"
              />
              {label ? (
                <text
                  x={face.box.x}
                  y={Math.max(fontSize, face.box.y - 4)}
                  className="face-label"
                  fontSize={fontSize}
                >
                  {label.score === undefined
                    ? label.label
                    : `${label.label} · similarity ${label.score.toFixed(2)}`}
                </text>
              ) : null}
              {face.landmarks.map((pt, li) => (
                <circle
                  key={`${key}:lm:${li}`}
                  cx={pt.x}
                  cy={pt.y}
                  r={Math.max(2, Math.min(imageWidth, imageHeight) * 0.004)}
                  className="face-landmark"
                />
              ))}
            </g>
          );
        })}
      </svg>
    </div>
  );
}
