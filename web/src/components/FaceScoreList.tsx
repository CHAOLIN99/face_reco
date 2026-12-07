import type { FaceDetection } from '../detection/types';

interface FaceScoreListProps {
  faces: readonly FaceDetection[];
}

export function FaceScoreList({ faces }: FaceScoreListProps) {
  if (faces.length === 0) {
    return null;
  }

  return (
    <section className="face-scores" aria-labelledby="face-scores-heading">
      <h2 id="face-scores-heading" className="face-scores-heading">
        Detector scores
      </h2>
      <ol className="face-scores-list">
        {faces.map((face, index) => (
          <li
            key={[
              face.box.x,
              face.box.y,
              face.box.width,
              face.box.height,
              face.score,
            ].join(':')}
          >
            Face {index + 1}: detector score {face.score.toFixed(3)}
          </li>
        ))}
      </ol>
    </section>
  );
}