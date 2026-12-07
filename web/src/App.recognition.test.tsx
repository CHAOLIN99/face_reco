import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import App from './App';
import type { DetectResult } from './detection/postprocess';
import type { FaceDetection } from './detection/types';
import { EMBEDDING_DIM, MODEL_ID } from './recognition/constants';
import type { GalleryPerson } from './recognition/gallery';
import { TOO_SMALL_LABEL } from './recognition/selectFaces';

const detectFaces = vi.fn<(...args: never[]) => Promise<DetectResult>>();
const listPeople = vi.fn<() => Promise<GalleryPerson[]>>();
const addEmbeddingForName =
  vi.fn<(name: string, embedding: Float32Array) => Promise<GalleryPerson>>();
const clearGallery = vi.fn<() => Promise<void>>();
const deletePerson = vi.fn<(id: string) => Promise<void>>();
const loadEmbedder = vi.fn<() => Promise<void>>(() => Promise.resolve());
const embedFace = vi.fn<() => Promise<Float32Array>>();
const embedFaces = vi.fn<() => Promise<Float32Array[]>>();
const alignFaceFromImageBitmap = vi.fn<() => Float32Array>();

vi.mock('./detection', async (importOriginal) => {
  const actual = await importOriginal<typeof import('./detection')>();
  return {
    ...actual,
    loadDetector: vi.fn(() => Promise.resolve()),
    detectFaces: (image: ImageBitmap, threshold?: number) =>
      detectFaces(image as never, threshold as never),
  };
});

vi.mock('./detection/imageDimensions', () => ({
  readImageDimensions: vi.fn(async () => ({ width: 200, height: 200 })),
}));

vi.mock('./recognition/gallery', async (importOriginal) => {
  const actual = await importOriginal<typeof import('./recognition/gallery')>();
  return {
    ...actual,
    listPeople: () => listPeople(),
    addEmbeddingForName: (name: string, embedding: Float32Array) =>
      addEmbeddingForName(name, embedding),
    deletePerson: (id: string) => deletePerson(id),
    clearGallery: () => clearGallery(),
  };
});

vi.mock('./recognition/embedder', () => ({
  loadEmbedder: () => loadEmbedder(),
  embedFace: () => embedFace(),
  embedFaces: () => embedFaces(),
}));

vi.mock('./recognition/align', async (importOriginal) => {
  const actual = await importOriginal<typeof import('./recognition/align')>();
  return {
    ...actual,
    alignFaceFromImageBitmap: () => alignFaceFromImageBitmap(),
  };
});

function makeFace(
  overrides: Partial<FaceDetection> = {},
): FaceDetection {
  return {
    box: { x: 40, y: 40, width: 80, height: 80, ...overrides.box },
    landmarks: overrides.landmarks ?? [
      { x: 55, y: 60 },
      { x: 95, y: 60 },
      { x: 75, y: 80 },
      { x: 60, y: 100 },
      { x: 90, y: 100 },
    ],
    score: overrides.score ?? 0.95,
  };
}

function detectResult(faces: FaceDetection[]): DetectResult {
  return {
    raw: faces,
    faces,
    letterbox: {
      originalWidth: 200,
      originalHeight: 200,
      scale: 1,
      contentWidth: 200,
      contentHeight: 200,
      padWidth: 640,
      padHeight: 640,
    },
  };
}

function makeFile(name: string): File {
  return new File([new Uint8Array([1, 2, 3, 4])], name, { type: 'image/jpeg' });
}

function makeFileList(file: File): FileList {
  const list = {
    0: file,
    length: 1,
    item: (index: number) => (index === 0 ? file : null),
  };
  return list as unknown as FileList;
}

function unitEmbedding(axis: number): Float32Array {
  const v = new Float32Array(EMBEDDING_DIM);
  v[axis] = 1;
  return v;
}

async function openPeopleTab() {
  fireEvent.click(screen.getByRole('tab', { name: /people/i }));
  await waitFor(() => {
    expect(screen.getByRole('button', { name: /add photo/i })).not.toBeDisabled();
  });
}

async function openDetectTab() {
  fireEvent.click(screen.getByRole('tab', { name: /detect/i }));
  await waitFor(() => {
    expect(
      screen.getByRole('button', { name: /browse files/i }),
    ).toBeInTheDocument();
  });
}

describe('App enrollment and recognition', () => {
  beforeEach(() => {
    detectFaces.mockReset();
    listPeople.mockReset();
    addEmbeddingForName.mockReset();
    clearGallery.mockReset();
    clearGallery.mockResolvedValue(undefined);
    deletePerson.mockReset();
    deletePerson.mockResolvedValue(undefined);
    loadEmbedder.mockReset();
    loadEmbedder.mockResolvedValue(undefined);
    embedFace.mockReset();
    embedFaces.mockReset();
    alignFaceFromImageBitmap.mockReset();
    alignFaceFromImageBitmap.mockReturnValue(new Float32Array(1 * 3 * 112 * 112));

    listPeople.mockResolvedValue([]);

    vi.stubGlobal(
      'createImageBitmap',
      vi.fn(async () => ({
        width: 200,
        height: 200,
        close: vi.fn(),
      })),
    );
    vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:test-image');
    vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
  });

  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('rejects enrollment when no face is found', async () => {
    detectFaces.mockResolvedValue(detectResult([]));

    render(<App />);
    await openPeopleTab();

    fireEvent.change(screen.getByLabelText(/^name$/i), {
      target: { value: 'Ada' },
    });
    fireEvent.change(screen.getByLabelText(/photo/i), {
      target: { files: makeFileList(makeFile('a.jpg')) },
    });
    fireEvent.click(screen.getByRole('button', { name: /add photo/i }));

    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent(/no face found/i);
    });
    expect(addEmbeddingForName).not.toHaveBeenCalled();
  });

  it('rejects enrollment when multiple faces are present', async () => {
    detectFaces.mockResolvedValue(
      detectResult([
        makeFace(),
        makeFace({ box: { x: 10, y: 10, width: 70, height: 70 } }),
      ]),
    );

    render(<App />);
    await openPeopleTab();

    fireEvent.change(screen.getByLabelText(/^name$/i), {
      target: { value: 'Ada' },
    });
    fireEvent.change(screen.getByLabelText(/photo/i), {
      target: { files: makeFileList(makeFile('a.jpg')) },
    });
    fireEvent.click(screen.getByRole('button', { name: /add photo/i }));

    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent(
        /this photo has 2 faces — use a photo with only this person/i,
      );
    });
    expect(addEmbeddingForName).not.toHaveBeenCalled();
  });

  it('does not create an object URL during enrollment', async () => {
    detectFaces.mockResolvedValue(detectResult([makeFace()]));
    embedFace.mockResolvedValue(unitEmbedding(0));
    const enrolled: GalleryPerson = {
      id: 'p1',
      displayName: 'Ada',
      embeddings: [unitEmbedding(0)],
      createdAt: 1,
      modelId: MODEL_ID,
    };
    addEmbeddingForName.mockResolvedValue(enrolled);
    listPeople
      .mockResolvedValueOnce([])
      .mockResolvedValueOnce([])
      .mockResolvedValue([enrolled]);

    render(<App />);
    await openPeopleTab();
    const createCallsBefore = (URL.createObjectURL as ReturnType<typeof vi.fn>)
      .mock.calls.length;

    fireEvent.change(screen.getByLabelText(/^name$/i), {
      target: { value: 'Ada' },
    });
    fireEvent.change(screen.getByLabelText(/photo/i), {
      target: { files: makeFileList(makeFile('a.jpg')) },
    });
    fireEvent.click(screen.getByRole('button', { name: /add photo/i }));

    await waitFor(() => {
      expect(addEmbeddingForName).toHaveBeenCalled();
    });
    expect(
      (URL.createObjectURL as ReturnType<typeof vi.fn>).mock.calls.length,
    ).toBe(createCallsBefore);
  });

  it('labels Unknown below threshold and the name above it', async () => {
    const enrolled: GalleryPerson[] = [
      {
        id: 'p1',
        displayName: 'Ada',
        embeddings: [unitEmbedding(0)],
        createdAt: 1,
        modelId: MODEL_ID,
      },
    ];
    listPeople.mockResolvedValue(enrolled);
    detectFaces.mockResolvedValue(detectResult([makeFace()]));
    // Cosine ≈ 0.50 vs Ada's unit(0) embedding.
    const mid = new Float32Array(EMBEDDING_DIM);
    mid[0] = 0.5;
    mid[1] = Math.sqrt(0.75);
    embedFaces.mockResolvedValue([mid]);

    render(<App />);

    await waitFor(() => {
      expect(
        screen.getByRole('button', { name: /browse files/i }),
      ).not.toBeDisabled();
    });

    const fileInput = document.querySelector(
      '#panel-detect input[type="file"]',
    );
    expect(fileInput).toBeTruthy();
    fireEvent.change(fileInput as HTMLInputElement, {
      target: { files: makeFileList(makeFile('probe.jpg')) },
    });

    await waitFor(() => {
      expect(screen.getAllByText(/ada/i).length).toBeGreaterThan(0);
      expect(screen.getAllByText(/similarity 0\.50/i).length).toBeGreaterThan(0);
    });

    const matchSlider = screen.getByLabelText(/match threshold \(calibrated on lfw\)/i);
    fireEvent.change(matchSlider, { target: { value: '0.60' } });

    await waitFor(() => {
      expect(screen.getAllByText(/unknown/i).length).toBeGreaterThan(0);
      expect(screen.getAllByText(/similarity 0\.50/i).length).toBeGreaterThan(0);
    });

    const list = screen.getByRole('list');
    expect(within(list).getByText(/unknown/i)).toBeInTheDocument();
  });

  it('after empty-gallery upload then enroll, Detect shows a name or Unknown', async () => {
    const face = makeFace();
    detectFaces.mockResolvedValue(detectResult([face]));
    embedFace.mockResolvedValue(unitEmbedding(0));
    embedFaces.mockResolvedValue([unitEmbedding(0)]);

    const enrolled: GalleryPerson = {
      id: 'p1',
      displayName: 'Ada',
      embeddings: [unitEmbedding(0)],
      createdAt: 1,
      modelId: MODEL_ID,
    };
    addEmbeddingForName.mockResolvedValue(enrolled);
    listPeople.mockResolvedValue([]);

    render(<App />);

    await waitFor(() => {
      expect(
        screen.getByRole('button', { name: /browse files/i }),
      ).not.toBeDisabled();
    });

    const detectInput = document.querySelector(
      '#panel-detect input[type="file"]',
    );
    fireEvent.change(detectInput as HTMLInputElement, {
      target: { files: makeFileList(makeFile('scene.jpg')) },
    });

    await waitFor(() => {
      expect(screen.getByText(/detector scores/i)).toBeInTheDocument();
    });
    expect(embedFaces).not.toHaveBeenCalled();

    listPeople.mockResolvedValue([enrolled]);
    await openPeopleTab();
    fireEvent.change(screen.getByLabelText(/^name$/i), {
      target: { value: 'Ada' },
    });
    fireEvent.change(screen.getByLabelText(/photo/i), {
      target: { files: makeFileList(makeFile('ada.jpg')) },
    });
    fireEvent.click(screen.getByRole('button', { name: /add photo/i }));

    await waitFor(() => {
      expect(addEmbeddingForName).toHaveBeenCalled();
      expect(screen.getByText(/saved a photo for ada/i)).toBeInTheDocument();
    });

    await openDetectTab();

    await waitFor(() => {
      expect(embedFaces).toHaveBeenCalled();
      const list = screen.getByRole('list');
      const text = list.textContent ?? '';
      expect(/ada|unknown/i.test(text)).toBe(true);
    });
  });

  it('labels faces below the min height as too small to recognise', async () => {
    const enrolled: GalleryPerson[] = [
      {
        id: 'p1',
        displayName: 'Ada',
        embeddings: [unitEmbedding(0)],
        createdAt: 1,
        modelId: MODEL_ID,
      },
    ];
    listPeople.mockResolvedValue(enrolled);
    const tiny = makeFace({ box: { x: 10, y: 10, width: 50, height: 50 } });
    detectFaces.mockResolvedValue(detectResult([tiny]));
    embedFaces.mockResolvedValue([]);

    render(<App />);

    await waitFor(() => {
      expect(
        screen.getByRole('button', { name: /browse files/i }),
      ).not.toBeDisabled();
    });

    const fileInput = document.querySelector(
      '#panel-detect input[type="file"]',
    );
    fireEvent.change(fileInput as HTMLInputElement, {
      target: { files: makeFileList(makeFile('tiny.jpg')) },
    });

    await waitFor(() => {
      expect(screen.getAllByText(TOO_SMALL_LABEL).length).toBeGreaterThan(0);
    });
    expect(embedFaces).not.toHaveBeenCalled();
  });

  it('forget everyone clears the gallery mock and labels', async () => {
    const enrolled: GalleryPerson[] = [
      {
        id: 'p1',
        displayName: 'Ada',
        embeddings: [unitEmbedding(0)],
        createdAt: 1,
        modelId: MODEL_ID,
      },
    ];
    listPeople.mockResolvedValue(enrolled);
    detectFaces.mockResolvedValue(detectResult([makeFace()]));
    embedFaces.mockResolvedValue([unitEmbedding(0)]);
    vi.spyOn(window, 'confirm').mockReturnValue(true);

    render(<App />);

    await waitFor(() => {
      expect(
        screen.getByRole('button', { name: /browse files/i }),
      ).not.toBeDisabled();
    });

    const fileInput = document.querySelector(
      '#panel-detect input[type="file"]',
    );
    fireEvent.change(fileInput as HTMLInputElement, {
      target: { files: makeFileList(makeFile('probe.jpg')) },
    });

    await waitFor(() => {
      expect(screen.getAllByText(/ada/i).length).toBeGreaterThan(0);
    });

    listPeople.mockResolvedValue([]);
    await openPeopleTab();
    fireEvent.click(screen.getByRole('button', { name: /forget everyone/i }));

    await waitFor(() => {
      expect(clearGallery).toHaveBeenCalled();
      expect(
        screen.getByText(/removed everyone from this browser/i),
      ).toBeInTheDocument();
    });

    await openDetectTab();
    await waitFor(() => {
      expect(screen.queryByText(/similarity/i)).not.toBeInTheDocument();
    });
  });

  it('clears enrollment status after delete or forget everyone', async () => {
    detectFaces.mockResolvedValue(detectResult([makeFace()]));
    embedFace.mockResolvedValue(unitEmbedding(0));
    const enrolled: GalleryPerson = {
      id: 'p1',
      displayName: 'Test Person',
      embeddings: [unitEmbedding(0)],
      createdAt: 1,
      modelId: MODEL_ID,
    };
    addEmbeddingForName.mockResolvedValue(enrolled);
    listPeople.mockResolvedValue([]);
    vi.spyOn(window, 'confirm').mockReturnValue(true);

    render(<App />);
    await openPeopleTab();

    listPeople.mockResolvedValue([enrolled]);
    fireEvent.change(screen.getByLabelText(/^name$/i), {
      target: { value: 'Test Person' },
    });
    fireEvent.change(screen.getByLabelText(/photo/i), {
      target: { files: makeFileList(makeFile('test.jpg')) },
    });
    fireEvent.click(screen.getByRole('button', { name: /add photo/i }));

    await waitFor(() => {
      expect(
        screen.getByText(/saved a photo for test person/i),
      ).toBeInTheDocument();
      expect(screen.getByText(/1 face detected/i)).toBeInTheDocument();
      expect(screen.getByRole('button', { name: /^delete$/i })).toBeInTheDocument();
    });

    listPeople.mockResolvedValue([]);
    fireEvent.click(screen.getByRole('button', { name: /^delete$/i }));

    await waitFor(() => {
      expect(deletePerson).toHaveBeenCalledWith('p1');
      expect(screen.getByText(/removed test person\./i)).toBeInTheDocument();
      expect(
        screen.queryByText(/saved a photo for test person/i),
      ).not.toBeInTheDocument();
      expect(screen.queryByText(/1 face detected/i)).not.toBeInTheDocument();
    });

    listPeople.mockResolvedValue([enrolled]);
    fireEvent.change(screen.getByLabelText(/^name$/i), {
      target: { value: 'Test Person' },
    });
    fireEvent.change(screen.getByLabelText(/photo/i), {
      target: { files: makeFileList(makeFile('test2.jpg')) },
    });
    fireEvent.click(screen.getByRole('button', { name: /add photo/i }));

    await waitFor(() => {
      expect(
        screen.getByText(/saved a photo for test person/i),
      ).toBeInTheDocument();
      expect(
        screen.getByRole('button', { name: /forget everyone/i }),
      ).toBeInTheDocument();
    });

    listPeople.mockResolvedValue([]);
    fireEvent.click(screen.getByRole('button', { name: /forget everyone/i }));

    await waitFor(() => {
      expect(clearGallery).toHaveBeenCalled();
      expect(
        screen.getByText(/removed everyone from this browser\./i),
      ).toBeInTheDocument();
      expect(
        screen.queryByText(/saved a photo for test person/i),
      ).not.toBeInTheDocument();
      expect(screen.queryByText(/1 face detected/i)).not.toBeInTheDocument();
    });
  });
});
