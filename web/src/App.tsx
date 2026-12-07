import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import { FaceOverlay } from './components/FaceOverlay';
import { FaceScoreList } from './components/FaceScoreList';
import { Header } from './components/Header';
import { ImageDropzone } from './components/ImageDropzone';
import { ScoreSlider } from './components/ScoreSlider';
import { StatusMessage, type AppStatus } from './components/StatusMessage';
import {
  MAX_IMAGE_PIXELS,
  SCORE_THRESHOLD_DEFAULT,
  detectFaces,
  filterDetections,
  loadDetector,
  validateImageFile,
  type FaceDetection,
} from './detection';
import { readImageDimensions } from './detection/imageDimensions';

interface LoadedImage {
  url: string;
  width: number;
  height: number;
}

const MODEL_LOAD_ERROR =
  'The face detector could not be loaded. Reload the page to try again.';
const DETECT_ERROR = 'Face detection failed for this image.';
const DECODE_ERROR =
  'Could not decode the image. The file may be corrupt or not a valid JPEG, PNG, or WebP.';

export default function App() {
  const [modelReady, setModelReady] = useState(false);
  const [modelError, setModelError] = useState<string | null>(null);
  const [processing, setProcessing] = useState(false);
  const [inputError, setInputError] = useState<string | null>(null);
  const [image, setImage] = useState<LoadedImage | null>(null);
  const [rawDetections, setRawDetections] = useState<FaceDetection[]>([]);
  const [scoreThreshold, setScoreThreshold] = useState(SCORE_THRESHOLD_DEFAULT);
  const [hasResult, setHasResult] = useState(false);
  const requestIdRef = useRef(0);

  useEffect(() => {
    let cancelled = false;
    loadDetector()
      .then(() => {
        if (!cancelled) {
          setModelReady(true);
        }
      })
      .catch((err: unknown) => {
        console.error(err);
        if (!cancelled) {
          setModelError(MODEL_LOAD_ERROR);
          setModelReady(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    return () => {
      if (image) {
        URL.revokeObjectURL(image.url);
      }
    };
  }, [image]);

  const faces = useMemo(
    () => filterDetections(rawDetections, scoreThreshold),
    [rawDetections, scoreThreshold],
  );

  const status: AppStatus = useMemo(() => {
    if (modelError) {
      return { kind: 'error', message: modelError };
    }
    if (!modelReady) {
      return { kind: 'model-loading' };
    }
    if (inputError) {
      return { kind: 'error', message: inputError };
    }
    if (processing) {
      return { kind: 'processing' };
    }
    if (hasResult) {
      return { kind: 'result', count: faces.length };
    }
    return { kind: 'ready' };
  }, [modelError, modelReady, inputError, processing, hasResult, faces.length]);

  const runDetection = useCallback(
    async (bitmap: ImageBitmap, threshold: number, requestId: number) => {
      try {
        const result = await detectFaces(bitmap, threshold);
        if (requestId !== requestIdRef.current) {
          return;
        }
        setRawDetections(result.raw);
        setHasResult(true);
        setInputError(null);
      } catch (err: unknown) {
        console.error(err);
        if (requestId !== requestIdRef.current) {
          return;
        }
        setInputError(DETECT_ERROR);
        setRawDetections([]);
        setHasResult(false);
      }
    },
    [],
  );

  const loadImageFile = useCallback(async (file: File): Promise<{
    loaded: LoadedImage;
    bitmap: ImageBitmap;
  }> => {
    const dims = await readImageDimensions(file);
    if (!dims) {
      throw new Error(DECODE_ERROR);
    }
    const pixels = dims.width * dims.height;
    if (pixels > MAX_IMAGE_PIXELS) {
      const mp = (pixels / 1_000_000).toFixed(1);
      throw new Error(
        `Image is too large (${dims.width}×${dims.height}, ${mp} MP). Maximum is ${MAX_IMAGE_PIXELS / 1_000_000} megapixels.`,
      );
    }

    const url = URL.createObjectURL(file);
    let bitmap: ImageBitmap | null = null;
    try {
      bitmap = await createImageBitmap(file);
      return {
        loaded: { url, width: bitmap.width, height: bitmap.height },
        bitmap,
      };
    } catch (err: unknown) {
      if (bitmap) {
        bitmap.close();
      }
      URL.revokeObjectURL(url);
      throw new Error(DECODE_ERROR, { cause: err });
    }
  }, []);

  const onFile = useCallback(
    async (file: File) => {
      const requestId = ++requestIdRef.current;
      setProcessing(true);
      setInputError(null);
      setHasResult(false);

      const validation = validateImageFile(file);
      if (!validation.ok) {
        if (requestId !== requestIdRef.current) {
          return;
        }
        setInputError(validation.message);
        setRawDetections([]);
        setProcessing(false);
        return;
      }

      if (!modelReady || modelError) {
        if (requestId !== requestIdRef.current) {
          return;
        }
        setInputError('The face detector is not ready yet.');
        setProcessing(false);
        return;
      }

      let bitmap: ImageBitmap | null = null;
      try {
        const { loaded, bitmap: decoded } = await loadImageFile(validation.file);
        if (requestId !== requestIdRef.current) {
          decoded.close();
          return;
        }
        bitmap = decoded;
        setImage(loaded);
        await runDetection(decoded, scoreThreshold, requestId);
      } catch (err: unknown) {
        if (requestId !== requestIdRef.current) {
          return;
        }
        const message =
          err instanceof Error ? err.message : DECODE_ERROR;
        setInputError(message);
        setHasResult(false);
        setRawDetections([]);
      } finally {
        if (bitmap) {
          bitmap.close();
        }
        if (requestId === requestIdRef.current) {
          setProcessing(false);
        }
      }
    },
    [modelReady, modelError, loadImageFile, runDetection, scoreThreshold],
  );

  return (
    <div className="app">
      <Header />
      <main className="app-main">
        <StatusMessage status={status} />
        <ImageDropzone
          disabled={!modelReady || Boolean(modelError) || processing}
          onFile={(file) => {
            void onFile(file);
          }}
        />
        <ScoreSlider
          value={scoreThreshold}
          onChange={setScoreThreshold}
          disabled={!hasResult || processing}
        />
        {image && hasResult ? (
          <>
            <FaceOverlay
              imageUrl={image.url}
              imageWidth={image.width}
              imageHeight={image.height}
              faces={faces}
            />
            <FaceScoreList faces={faces} />
          </>
        ) : null}
      </main>
    </div>
  );
}
