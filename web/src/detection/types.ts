export interface Point {
  x: number;
  y: number;
}

export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** One face detection in a coordinate space (padded model space or original image). */
export interface FaceDetection {
  box: BoundingBox;
  /** Five landmarks: right eye, left eye, nose tip, right mouth, left mouth. */
  landmarks: [Point, Point, Point, Point, Point];
  /** Detector score (sqrt(cls * obj)), not an identity probability. */
  score: number;
}

export interface LetterboxInfo {
  originalWidth: number;
  originalHeight: number;
  /** Scale to fit inside the model input (aspect preserved). */
  scale: number;
  /** Content size after scaling, before bottom/right padding. */
  contentWidth: number;
  contentHeight: number;
  /** Padded model input size (square for this model). */
  padWidth: number;
  padHeight: number;
}

export interface TensorView {
  data: Float32Array;
  dims: readonly number[];
}

export type StrideOutputs = {
  cls: TensorView;
  obj: TensorView;
  bbox: TensorView;
  kps: TensorView;
};