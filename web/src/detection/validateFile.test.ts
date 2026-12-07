import { describe, expect, it } from 'vitest';

import { MAX_FILE_BYTES } from './constants';
import { validateImageFile } from './validateFile';

function makeFile(
  name: string,
  type: string,
  size: number,
): File {
  const buffer = new Uint8Array(Math.min(size, 16));
  const file = new File([buffer], name, { type });
  Object.defineProperty(file, 'size', { value: size });
  return file;
}

describe('validateImageFile', () => {
  it('rejects unsupported MIME types', () => {
    const result = validateImageFile(makeFile('notes.gif', 'image/gif', 100));
    expect(result.ok).toBe(false);
    if (!result.ok) {
      expect(result.message).toMatch(/unsupported file type/i);
    }
  });

  it('rejects files over 20 MB', () => {
    const result = validateImageFile(
      makeFile('big.jpg', 'image/jpeg', MAX_FILE_BYTES + 1),
    );
    expect(result.ok).toBe(false);
    if (!result.ok) {
      expect(result.message).toMatch(/too large/i);
    }
  });

  it('accepts JPEG, PNG, and WebP under the size limit', () => {
    for (const [name, type] of [
      ['a.jpg', 'image/jpeg'],
      ['b.png', 'image/png'],
      ['c.webp', 'image/webp'],
    ] as const) {
      const result = validateImageFile(makeFile(name, type, 1024));
      expect(result.ok).toBe(true);
    }
  });
});