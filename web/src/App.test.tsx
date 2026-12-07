import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import App from './App';
import type { DetectResult } from './detection/postprocess';

const detectDeferred: Array<{
  resolve: (value: DetectResult) => void;
  reject: (reason?: unknown) => void;
}> = [];

const bitmapDeferred: Array<{
  resolve: (value: ImageBitmap) => void;
  reject: (reason?: unknown) => void;
}> = [];

vi.mock('./detection', async (importOriginal) => {
  const actual = await importOriginal<typeof import('./detection')>();
  return {
    ...actual,
    loadDetector: vi.fn(() => Promise.resolve()),
    detectFaces: vi.fn(
      () =>
        new Promise<DetectResult>((resolve, reject) => {
          detectDeferred.push({ resolve, reject });
        }),
    ),
  };
});

vi.mock('./detection/imageDimensions', () => ({
  readImageDimensions: vi.fn(async () => ({ width: 100, height: 100 })),
}));

function makeFile(name: string, type: string): File {
  return new File([new Uint8Array([1, 2, 3, 4])], name, { type });
}

function makeFileList(file: File): FileList {
  const list = {
    0: file,
    length: 1,
    item: (index: number) => (index === 0 ? file : null),
  };
  return list as unknown as FileList;
}

function upload(file: File) {
  const input = document.querySelector(
    'input[type="file"]',
  ) as HTMLInputElement;
  fireEvent.change(input, { target: { files: makeFileList(file) } });
}

describe('App file-selection races', () => {
  beforeEach(() => {
    detectDeferred.length = 0;
    bitmapDeferred.length = 0;
    vi.stubGlobal(
      'createImageBitmap',
      vi.fn(
        () =>
          new Promise<ImageBitmap>((resolve, reject) => {
            bitmapDeferred.push({ resolve, reject });
          }),
      ),
    );
    vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:test-image');
    vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('does not let a stale decode overwrite a newer validation error', async () => {
    render(<App />);

    await waitFor(() => {
      expect(
        screen.getByRole('button', { name: /browse files/i }),
      ).not.toBeDisabled();
    });

    upload(makeFile('first.jpg', 'image/jpeg'));

    await waitFor(() => {
      expect(bitmapDeferred).toHaveLength(1);
    });

    // Second selection fails validation while the first decode is still pending.
    upload(makeFile('second.gif', 'image/gif'));

    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent(
        /unsupported file type/i,
      );
    });

    const fakeBitmap = {
      width: 100,
      height: 100,
      close: vi.fn(),
    } as unknown as ImageBitmap;
    await act(async () => {
      bitmapDeferred[0]?.resolve(fakeBitmap);
      await Promise.resolve();
    });

    // Stale success must not clear the newer error or show results.
    expect(screen.getByRole('alert')).toHaveTextContent(
      /unsupported file type/i,
    );
    expect(screen.queryByAltText(/uploaded image/i)).toBeNull();
    expect(detectDeferred).toHaveLength(0);
  });
});
