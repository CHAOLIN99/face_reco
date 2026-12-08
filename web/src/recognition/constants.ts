/**
 * SHA-256 of `face_embedding_r18_hsface20k_distill_int8.onnx`
 * (see web/public/models/README.md). Stored with each gallery entry so a
 * model swap forces re-enrollment.
 */
export const MODEL_ID =
  '223b1128b83d62141bdd76cd32599d9b4d5357811ed95add24a8ed904cbc6b8c';

export const MODEL_PATH = 'models/face_embedding_r18_hsface20k_distill_int8.onnx';
export const MODEL_INPUT_NAME = 'input';
export const MODEL_OUTPUT_NAME = 'embedding';

export const EMBEDDING_DIM = 512;
export const ALIGN_SIZE = 112;

/**
 * ArcFace 5-point template for 112×112 crops, in the same landmark order as
 * YuNet: right eye, left eye, nose, right mouth, left mouth.
 */
export const ARCFACE_TEMPLATE: readonly [
  { x: number; y: number },
  { x: number; y: number },
  { x: number; y: number },
  { x: number; y: number },
  { x: number; y: number },
] = [
  { x: 38.2946, y: 51.6963 },
  { x: 73.5318, y: 51.5014 },
  { x: 56.0252, y: 71.7366 },
  { x: 41.5493, y: 92.3655 },
  { x: 70.7299, y: 92.2041 },
];

/**
 * Default match threshold, calibrated on LFW view-2 mismatch pairs with the
 * browser's detection path: the lowest cosine with FAR <= 1e-3 is 0.2855
 * (TAR 0.961), rounded up to 0.29.
 * Calibrated and evaluated on the same LFW pairs.
 * At 0.29: 2 false accepts of 2,983 (95% upper FAR 2.11e-3), TAR 0.959.
 * See docs/evaluation/students-2026-12.md. A similarity score is not a
 * probability or proof of identity.
 */
export const MATCH_THRESHOLD_DEFAULT = 0.29;

export const MATCH_THRESHOLD_MIN = 0.2;
export const MATCH_THRESHOLD_MAX = 0.8;

/**
 * Shared enrollment + recognition minimum: reject when the face box height is
 * below this many pixels in the original image.
 */
export const MIN_FACE_SIDE_PX = 64;

/** Recognise at most this many faces per image (largest boxes first). */
export const MAX_RECOGNIZE_FACES = 20;

export const PERSON_NAME_MIN = 1;
export const PERSON_NAME_MAX = 60;

export const GALLERY_DB_NAME = 'face-studio-gallery';
export const GALLERY_DB_VERSION = 1;
export const GALLERY_STORE = 'people';
