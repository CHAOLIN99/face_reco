import { describe, expect, it } from 'vitest';

import { parseImageDimensions, readImageDimensions } from './imageDimensions';

function pngHeader(width: number, height: number): Uint8Array {
  const bytes = new Uint8Array(24);
  bytes.set([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a], 0);
  // IHDR length = 13
  bytes[11] = 13;
  bytes.set([0x49, 0x48, 0x44, 0x52], 12);
  writeUint32Be(bytes, 16, width);
  writeUint32Be(bytes, 20, height);
  return bytes;
}

function jpegSof0(width: number, height: number): Uint8Array {
  // SOI + APP0 (skipped) + SOF0 with dimensions
  const bytes = new Uint8Array(2 + 18 + 10);
  let o = 0;
  bytes[o++] = 0xff;
  bytes[o++] = 0xd8;
  // APP0 length 16
  bytes[o++] = 0xff;
  bytes[o++] = 0xe0;
  bytes[o++] = 0x00;
  bytes[o++] = 0x10;
  o += 14; // skip APP0 payload
  // SOF0
  bytes[o++] = 0xff;
  bytes[o++] = 0xc0;
  bytes[o++] = 0x00;
  bytes[o++] = 0x0b; // length
  bytes[o++] = 0x08; // precision
  bytes[o++] = (height >> 8) & 0xff;
  bytes[o++] = height & 0xff;
  bytes[o++] = (width >> 8) & 0xff;
  bytes[o] = width & 0xff;
  return bytes;
}

/** SOI + ~70 KB of APP1/APP2 (segment length is uint16) + SOF0 past the old 64 KB cap. */
function jpegWithLargeApp1(width: number, height: number): Uint8Array {
  const app1Payload = 40 * 1024;
  const app2Payload = 30 * 1024;
  const app1Length = 2 + app1Payload;
  const app2Length = 2 + app2Payload;
  const bytes = new Uint8Array(2 + 2 + app1Length + 2 + app2Length + 10);
  let o = 0;
  bytes[o++] = 0xff;
  bytes[o++] = 0xd8;
  bytes[o++] = 0xff;
  bytes[o++] = 0xe1; // APP1
  bytes[o++] = (app1Length >> 8) & 0xff;
  bytes[o++] = app1Length & 0xff;
  o += app1Payload;
  bytes[o++] = 0xff;
  bytes[o++] = 0xe2; // APP2
  bytes[o++] = (app2Length >> 8) & 0xff;
  bytes[o++] = app2Length & 0xff;
  o += app2Payload;
  bytes[o++] = 0xff;
  bytes[o++] = 0xc0;
  bytes[o++] = 0x00;
  bytes[o++] = 0x0b;
  bytes[o++] = 0x08;
  bytes[o++] = (height >> 8) & 0xff;
  bytes[o++] = height & 0xff;
  bytes[o++] = (width >> 8) & 0xff;
  bytes[o] = width & 0xff;
  return bytes;
}

function webpVp8x(width: number, height: number): Uint8Array {
  const bytes = new Uint8Array(30);
  bytes.set([0x52, 0x49, 0x46, 0x46], 0);
  writeUint32Le(bytes, 4, 22);
  bytes.set([0x57, 0x45, 0x42, 0x50], 8);
  bytes.set([0x56, 0x50, 0x38, 0x58], 12); // VP8X
  writeUint32Le(bytes, 16, 10);
  writeUint24Le(bytes, 24, width - 1);
  writeUint24Le(bytes, 27, height - 1);
  return bytes;
}

function webpVp8(width: number, height: number): Uint8Array {
  const payload = new Uint8Array(10);
  payload[0] = 0x00; // keyframe
  payload[3] = 0x9d;
  payload[4] = 0x01;
  payload[5] = 0x2a;
  writeUint16Le(payload, 6, width);
  writeUint16Le(payload, 8, height);

  const bytes = new Uint8Array(20 + payload.length);
  bytes.set([0x52, 0x49, 0x46, 0x46], 0);
  writeUint32Le(bytes, 4, 12 + payload.length);
  bytes.set([0x57, 0x45, 0x42, 0x50], 8);
  bytes.set([0x56, 0x50, 0x38, 0x20], 12); // "VP8 "
  writeUint32Le(bytes, 16, payload.length);
  bytes.set(payload, 20);
  return bytes;
}

function webpVp8l(width: number, height: number): Uint8Array {
  const bits = (width - 1) | ((height - 1) << 14);
  const payload = new Uint8Array(5);
  payload[0] = 0x2f;
  writeUint32Le(payload, 1, bits);

  const bytes = new Uint8Array(20 + payload.length);
  bytes.set([0x52, 0x49, 0x46, 0x46], 0);
  writeUint32Le(bytes, 4, 12 + payload.length);
  bytes.set([0x57, 0x45, 0x42, 0x50], 8);
  bytes.set([0x56, 0x50, 0x38, 0x4c], 12); // VP8L
  writeUint32Le(bytes, 16, payload.length);
  bytes.set(payload, 20);
  return bytes;
}

function writeUint16Le(bytes: Uint8Array, offset: number, value: number): void {
  bytes[offset] = value & 0xff;
  bytes[offset + 1] = (value >> 8) & 0xff;
}

function writeUint24Le(bytes: Uint8Array, offset: number, value: number): void {
  bytes[offset] = value & 0xff;
  bytes[offset + 1] = (value >> 8) & 0xff;
  bytes[offset + 2] = (value >> 16) & 0xff;
}

function writeUint32Be(bytes: Uint8Array, offset: number, value: number): void {
  bytes[offset] = (value >>> 24) & 0xff;
  bytes[offset + 1] = (value >>> 16) & 0xff;
  bytes[offset + 2] = (value >>> 8) & 0xff;
  bytes[offset + 3] = value & 0xff;
}

function writeUint32Le(bytes: Uint8Array, offset: number, value: number): void {
  bytes[offset] = value & 0xff;
  bytes[offset + 1] = (value >>> 8) & 0xff;
  bytes[offset + 2] = (value >>> 16) & 0xff;
  bytes[offset + 3] = (value >>> 24) & 0xff;
}

describe('parseImageDimensions', () => {
  it('reads PNG IHDR width and height', () => {
    expect(parseImageDimensions(pngHeader(3200, 1800))).toEqual({
      width: 3200,
      height: 1800,
    });
  });

  it('reads JPEG SOF0 width and height, skipping prior segments', () => {
    expect(parseImageDimensions(jpegSof0(1920, 1080))).toEqual({
      width: 1920,
      height: 1080,
    });
  });

  it('reads JPEG dimensions when SOF0 is past 64 KB due to a large APP1', async () => {
    const bytes = jpegWithLargeApp1(4032, 3024);
    expect(parseImageDimensions(bytes)).toEqual({ width: 4032, height: 3024 });
    const header = bytes.buffer.slice(
      bytes.byteOffset,
      bytes.byteOffset + bytes.byteLength,
    ) as ArrayBuffer;
    expect(await readImageDimensions(new Blob([header]))).toEqual({
      width: 4032,
      height: 3024,
    });
  });

  it('reads WebP VP8X / VP8 / VP8L dimensions', () => {
    expect(parseImageDimensions(webpVp8x(800, 600))).toEqual({
      width: 800,
      height: 600,
    });
    expect(parseImageDimensions(webpVp8(640, 480))).toEqual({
      width: 640,
      height: 480,
    });
    expect(parseImageDimensions(webpVp8l(321, 123))).toEqual({
      width: 321,
      height: 123,
    });
  });

  it('rejects truncated and garbage input', () => {
    expect(parseImageDimensions(new Uint8Array([1, 2, 3, 4]))).toBeNull();
    expect(parseImageDimensions(pngHeader(10, 10).slice(0, 20))).toBeNull();
    expect(parseImageDimensions(new Uint8Array(64).fill(0))).toBeNull();
  });
});
