import type { FaceDetection } from '../detection/types';

interface FaceOverlayProps {
  imageUrl: string;
  imageWidth: number;
  imageHeight: number;
  faces: readonly FaceDetection[];
}

export function FaceOverlay({
  imageUrl,
  imageWidth,
  imageHeight,
  faces,
}: FaceOverlayProps) {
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
          const faceKey = [
            face.box.x,
            face.box.y,
            face.box.width,
            face.box.height,
            face.score,
          ].join(':');
          return (
            <g key={faceKey}>
              <rect
                x={face.box.x}
                y={face.box.y}
                width={face.box.width}
                height={face.box.height}
                className="face-box"
              />
              {face.landmarks.map((pt, li) => (
                <circle
                  key={`${faceKey}:lm:${li}`}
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