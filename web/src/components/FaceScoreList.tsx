import type { FaceDetection } from '../detection/types';
import { faceKey } from '../recognition/selectFaces';
import type { FaceLabel } from './FaceOverlay';

interface FaceScoreListProps {
  faces: readonly FaceDetection[];
  labelsByKey?: ReadonlyMap<string, FaceLabel>;
  recognitionEnabled: boolean;
}

export function FaceScoreList({
  faces,
  labelsByKey,
  recognitionEnabled,
}: FaceScoreListProps) {
  if (faces.length === 0) {
    return null;
  }

  return (
    <section className="face-scores" aria-labelledby="face-scores-heading">
      <h2 id="face-scores-heading" className="face-scores-heading">
        {recognitionEnabled ? 'Faces' : 'Detector scores'}
      </h2>
      <ol className="face-scores-list">
        {faces.map((face, index) => {
          const key = faceKey(face);
          const label = labelsByKey?.get(key);
          return (
            <li key={key}>
              {label ? (
                <>
                  Face {index + 1}: {label.label}
                  {label.score === undefined
                    ? null
                    : ` · similarity ${label.score.toFixed(2)}`}
                  <span className="face-scores-detector">
                    {' '}
                    (detector {face.score.toFixed(3)})
                  </span>
                </>
              ) : (
                <>
                  Face {index + 1}: detector score {face.score.toFixed(3)}
                </>
              )}
            </li>
          );
        })}
      </ol>
    </section>
  );
}
