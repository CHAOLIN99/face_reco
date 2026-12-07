import { describe, expect, it } from 'vitest';

import { rgbaToNchwBgr } from './preprocess';

describe('rgbaToNchwBgr', () => {
  it('stores B then G then R planes in NCHW order', () => {
    // 2×2 pixels with distinct R/G/B so plane order is unambiguous.
    // pixel0: R=1 G=2 B=3; pixel1: R=4 G=5 B=6;
    // pixel2: R=7 G=8 B=9; pixel3: R=10 G=11 B=12.
    const rgba = new Uint8ClampedArray([
      1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255,
    ]);
    const out = rgbaToNchwBgr(rgba, 2, 2);
    const plane = 4;

    // B plane
    expect(Array.from(out.slice(0, plane))).toEqual([3, 6, 9, 12]);
    // G plane
    expect(Array.from(out.slice(plane, 2 * plane))).toEqual([2, 5, 8, 11]);
    // R plane
    expect(Array.from(out.slice(2 * plane, 3 * plane))).toEqual([1, 4, 7, 10]);
  });
});
