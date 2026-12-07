import { SCORE_THRESHOLD_MIN, STRIDES } from './constants';
import type { FaceDetection, StrideOutputs, TensorView } from './types';

function clamp01(value: number): number {
  if (value < 0) return 0;
  if (value > 1) return 1;
  return value;
}

function readScore(cls: TensorView, obj: TensorView, idx: number): number {
  const clsScore = clamp01(cls.data[idx] ?? 0);
  const objScore = clamp01(obj.data[idx] ?? 0);
  return Math.sqrt(clsScore * objScore);
}

/**
 * Decode one YuNet stride head into face candidates.
 * Matches OpenCV FaceDetectorYNImpl::postProcess (face_detect.cpp, 4.8+).
 */
export function decodeStride(
  stride: number,
  padWidth: number,
  padHeight: number,
  outputs: StrideOutputs,
  scoreThreshold: number,
): FaceDetection[] {
  const cols = Math.floor(padWidth / stride);
  const rows = Math.floor(padHeight / stride);
  const faces: FaceDetection[] = [];

  const { cls, obj, bbox, kps } = outputs;

  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < cols; c += 1) {
      const idx = r * cols + c;
      const score = readScore(cls, obj, idx);
      if (score < scoreThreshold) {
        continue;
      }

      const bx0 = bbox.data[idx * 4 + 0] ?? 0;
      const bx1 = bbox.data[idx * 4 + 1] ?? 0;
      const bx2 = bbox.data[idx * 4 + 2] ?? 0;
      const bx3 = bbox.data[idx * 4 + 3] ?? 0;

      const cx = (c + bx0) * stride;
      const cy = (r + bx1) * stride;
      const w = Math.exp(bx2) * stride;
      const h = Math.exp(bx3) * stride;
      const x = cx - w / 2;
      const y = cy - h / 2;

      const landmarks: FaceDetection['landmarks'] = [
        {
          x: ((kps.data[idx * 10 + 0] ?? 0) + c) * stride,
          y: ((kps.data[idx * 10 + 1] ?? 0) + r) * stride,
        },
        {
          x: ((kps.data[idx * 10 + 2] ?? 0) + c) * stride,
          y: ((kps.data[idx * 10 + 3] ?? 0) + r) * stride,
        },
        {
          x: ((kps.data[idx * 10 + 4] ?? 0) + c) * stride,
          y: ((kps.data[idx * 10 + 5] ?? 0) + r) * stride,
        },
        {
          x: ((kps.data[idx * 10 + 6] ?? 0) + c) * stride,
          y: ((kps.data[idx * 10 + 7] ?? 0) + r) * stride,
        },
        {
          x: ((kps.data[idx * 10 + 8] ?? 0) + c) * stride,
          y: ((kps.data[idx * 10 + 9] ?? 0) + r) * stride,
        },
      ];

      faces.push({
        box: { x, y, width: w, height: h },
        landmarks,
        score,
      });
    }
  }

  return faces;
}

export interface ModelOutputs {
  cls_8: TensorView;
  cls_16: TensorView;
  cls_32: TensorView;
  obj_8: TensorView;
  obj_16: TensorView;
  obj_32: TensorView;
  bbox_8: TensorView;
  bbox_16: TensorView;
  bbox_32: TensorView;
  kps_8: TensorView;
  kps_16: TensorView;
  kps_32: TensorView;
}

function headForStride(
  outputs: ModelOutputs,
  stride: (typeof STRIDES)[number],
): StrideOutputs {
  switch (stride) {
    case 8:
      return {
        cls: outputs.cls_8,
        obj: outputs.obj_8,
        bbox: outputs.bbox_8,
        kps: outputs.kps_8,
      };
    case 16:
      return {
        cls: outputs.cls_16,
        obj: outputs.obj_16,
        bbox: outputs.bbox_16,
        kps: outputs.kps_16,
      };
    case 32:
      return {
        cls: outputs.cls_32,
        obj: outputs.obj_32,
        bbox: outputs.bbox_32,
        kps: outputs.kps_32,
      };
  }
}

/**
 * Decode all YuNet stride heads. Default score floor is the slider minimum
 * so UI can re-filter without re-running the model.
 */
export function decodeYunet(
  outputs: ModelOutputs,
  padWidth: number,
  padHeight: number,
  scoreThreshold: number = SCORE_THRESHOLD_MIN,
): FaceDetection[] {
  const faces: FaceDetection[] = [];
  for (const stride of STRIDES) {
    faces.push(
      ...decodeStride(
        stride,
        padWidth,
        padHeight,
        headForStride(outputs, stride),
        scoreThreshold,
      ),
    );
  }
  return faces;
}
