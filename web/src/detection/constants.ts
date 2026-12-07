/**
 * YuNet / FaceDetectorYN defaults from opencv_zoo demo
 * (models/face_detection_yunet/demo.py and OpenCV FaceDetectorYN create defaults).
 */
export const SCORE_THRESHOLD_DEFAULT = 0.9;
export const NMS_THRESHOLD = 0.3;
export const TOP_K = 5000;

/** Slider / re-filter floor; also used as decode candidate floor. */
export const SCORE_THRESHOLD_MIN = 0.5;
export const SCORE_THRESHOLD_MAX = 0.99;

/** Observed fixed input shape of face_detection_yunet_2023mar.onnx */
export const MODEL_INPUT_HEIGHT = 640;
export const MODEL_INPUT_WIDTH = 640;
export const MODEL_INPUT_NAME = 'input';

export const STRIDES = [8, 16, 32] as const;

export const OUTPUT_NAMES = [
  'cls_8',
  'cls_16',
  'cls_32',
  'obj_8',
  'obj_16',
  'obj_32',
  'bbox_8',
  'bbox_16',
  'bbox_32',
  'kps_8',
  'kps_16',
  'kps_32',
] as const;

export const MODEL_PATH = 'models/face_detection_yunet_2023mar.onnx';

/** Reject decoded images larger than this many pixels (width × height). */
export const MAX_IMAGE_PIXELS = 40_000_000;

export const MAX_FILE_BYTES = 20 * 1024 * 1024;
export const ACCEPTED_MIME_TYPES = [
  'image/jpeg',
  'image/png',
  'image/webp',
] as const;