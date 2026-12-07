import { describe, expect, it } from 'vitest';

import { decodeStride, decodeYunet, type ModelOutputs } from './decode';
import type { TensorView } from './types';

function emptyTensor(length: number, lastDim: number): TensorView {
  return {
    data: new Float32Array(length * lastDim),
    dims: [1, length, lastDim],
  };
}

function makeStrideOutputs(
  cols: number,
  rows: number,
  fill: (idx: number, put: {
    setCls: (v: number) => void;
    setObj: (v: number) => void;
    setBbox: (dx: number, dy: number, logW: number, logH: number) => void;
    setKps: (values: number[]) => void;
  }) => void,
) {
  const count = cols * rows;
  const cls = emptyTensor(count, 1);
  const obj = emptyTensor(count, 1);
  const bbox = emptyTensor(count, 4);
  const kps = emptyTensor(count, 10);

  for (let idx = 0; idx < count; idx += 1) {
    fill(idx, {
      setCls: (v) => {
        cls.data[idx] = v;
      },
      setObj: (v) => {
        obj.data[idx] = v;
      },
      setBbox: (dx, dy, logW, logH) => {
        bbox.data[idx * 4 + 0] = dx;
        bbox.data[idx * 4 + 1] = dy;
        bbox.data[idx * 4 + 2] = logW;
        bbox.data[idx * 4 + 3] = logH;
      },
      setKps: (values) => {
        for (let i = 0; i < 10; i += 1) {
          kps.data[idx * 10 + i] = values[i] ?? 0;
        }
      },
    });
  }

  return { cls, obj, bbox, kps };
}

describe('decodeStride', () => {
  it('decodes a known box, score, and landmarks for stride 8', () => {
    const padW = 32;
    const padH = 32;
    const stride = 8;
    const cols = padW / stride; // 4
    const rows = padH / stride; // 4
    const r = 1;
    const c = 2;
    const idx = r * cols + c;

    const outputs = makeStrideOutputs(cols, rows, (i, api) => {
      if (i !== idx) return;
      api.setCls(0.81);
      api.setObj(1.0);
      // cx = (2 + 0.5)*8 = 20, cy = (1 + 0.25)*8 = 10
      // w = exp(0)*8 = 8, h = exp(Math.log(2))*8 = 16
      api.setBbox(0.5, 0.25, 0, Math.log(2));
      api.setKps([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]);
    });

    const faces = decodeStride(stride, padW, padH, outputs, 0.5);
    expect(faces).toHaveLength(1);
    const face = faces[0];
    if (!face) throw new Error('expected face');

    expect(face.score).toBeCloseTo(Math.sqrt(0.81 * 1), 5);
    expect(face.box.x).toBeCloseTo(20 - 4, 5);
    expect(face.box.y).toBeCloseTo(10 - 8, 5);
    expect(face.box.width).toBeCloseTo(8, 5);
    expect(face.box.height).toBeCloseTo(16, 5);

    expect(face.landmarks[0].x).toBeCloseTo((0.1 + c) * stride, 5);
    expect(face.landmarks[0].y).toBeCloseTo((0.2 + r) * stride, 5);
    expect(face.landmarks[4].x).toBeCloseTo((0.9 + c) * stride, 5);
    expect(face.landmarks[4].y).toBeCloseTo((1.0 + r) * stride, 5);
  });

  it('decodes stride 16 independently and clamps scores into [0, 1]', () => {
    const padW = 32;
    const padH = 32;
    const stride = 16;
    const cols = padW / stride; // 2
    const rows = padH / stride; // 2
    const r = 0;
    const c = 1;
    const idx = r * cols + c;

    const outputs = makeStrideOutputs(cols, rows, (i, api) => {
      if (i !== idx) return;
      // Clamp case: cls > 1 and obj < 0 → clamp to 1 and 0 → score 0
      api.setCls(1.5);
      api.setObj(-0.2);
      api.setBbox(0, 0, 0, 0);
      api.setKps(new Array(10).fill(0));
    });

    const below = decodeStride(stride, padW, padH, outputs, 0.01);
    expect(below).toHaveLength(0);

    // Positive clamp case: cls=2 → 1, obj=0.25 → 0.25, score = 0.5
    const outputs2 = makeStrideOutputs(cols, rows, (i, api) => {
      if (i !== idx) return;
      api.setCls(2);
      api.setObj(0.25);
      api.setBbox(0, 0, Math.log(1), Math.log(1));
      api.setKps(new Array(10).fill(0));
    });
    const faces = decodeStride(stride, padW, padH, outputs2, 0.4);
    expect(faces).toHaveLength(1);
    expect(faces[0]?.score).toBeCloseTo(0.5, 5);
    // cx = (1+0)*16=16, cy=0, w=16, h=16 → x=8, y=-8
    expect(faces[0]?.box.x).toBeCloseTo(8, 5);
    expect(faces[0]?.box.y).toBeCloseTo(-8, 5);
  });
});

describe('decodeYunet', () => {
  it('merges candidates from multiple strides', () => {
    const pad = 32;
    const zeros = (n: number, d: number): TensorView => emptyTensor(n, d);

    // stride 8: 4x4=16; stride 16: 2x2=4; stride 32: 1x1=1
    const outputs: ModelOutputs = {
      cls_8: zeros(16, 1),
      cls_16: zeros(4, 1),
      cls_32: zeros(1, 1),
      obj_8: zeros(16, 1),
      obj_16: zeros(4, 1),
      obj_32: zeros(1, 1),
      bbox_8: zeros(16, 4),
      bbox_16: zeros(4, 4),
      bbox_32: zeros(1, 4),
      kps_8: zeros(16, 10),
      kps_16: zeros(4, 10),
      kps_32: zeros(1, 10),
    };

    // One hit on stride 8 at (0,0), one on stride 32 at (0,0)
    outputs.cls_8.data[0] = 1;
    outputs.obj_8.data[0] = 1;
    outputs.bbox_8.data[2] = 0;
    outputs.bbox_8.data[3] = 0;

    outputs.cls_32.data[0] = 1;
    outputs.obj_32.data[0] = 1;
    outputs.bbox_32.data[2] = 0;
    outputs.bbox_32.data[3] = 0;

    const faces = decodeYunet(outputs, pad, pad, 0.5);
    expect(faces).toHaveLength(2);
  });
});