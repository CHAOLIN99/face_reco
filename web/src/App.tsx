import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import { AppTabs, type AppTab } from './components/AppTabs';
import { FaceOverlay, type FaceLabel } from './components/FaceOverlay';
import { FaceScoreList } from './components/FaceScoreList';
import { Header } from './components/Header';
import { ImageDropzone } from './components/ImageDropzone';
import { MatchThresholdSlider } from './components/MatchThresholdSlider';
import { PeoplePanel } from './components/PeoplePanel';
import { ScoreSlider } from './components/ScoreSlider';
import { StatusMessage, type AppStatus } from './components/StatusMessage';
import {
  MAX_IMAGE_PIXELS,
  SCORE_THRESHOLD_DEFAULT,
  SCORE_THRESHOLD_MIN,
  detectFaces,
  filterDetections,
  loadDetector,
  validateImageFile,
  type FaceDetection,
} from './detection';
import { readImageDimensions } from './detection/imageDimensions';
import { alignFaceFromImageBitmap } from './recognition/align';
import {
  MATCH_THRESHOLD_DEFAULT,
  MAX_RECOGNIZE_FACES,
  MODEL_ID,
} from './recognition/constants';
import { embedFace, embedFaces, loadEmbedder } from './recognition/embedder';
import {
  addEmbeddingForName,
  clearGallery,
  countUsablePeople,
  deletePerson,
  GalleryError,
  listPeople,
  validatePersonName,
  type GalleryPerson,
} from './recognition/gallery';
import { candidatesFromGallery, matchEmbedding } from './recognition/match';
import {
  faceKey,
  isFaceTooSmall,
  selectFacesForRecognition,
  TOO_SMALL_LABEL,
} from './recognition/selectFaces';

interface LoadedImage {
  url: string;
  width: number;
  height: number;
}

interface StoredFaceEmbedding {
  key: string;
  embedding: Float32Array;
}

const MODEL_LOAD_ERROR =
  'The face detector could not be loaded. Reload the page to try again.';
const DETECT_ERROR = 'Face detection failed for this image.';
const DECODE_ERROR =
  'Could not decode the image. The file may be corrupt or not a valid JPEG, PNG, or WebP.';
const EMBED_ERROR = 'Face recognition failed for this image.';
const ENROLL_ERROR = 'Could not enroll this face.';
const REUPLOAD_FOR_RECOGNITION =
  'Upload the photo again to recognise people';

function galleryUserMessage(err: unknown): string {
  if (err instanceof GalleryError) {
    return err.message;
  }
  return 'Face gallery storage failed. Detection still works without enrollment.';
}

export default function App() {
  const [tab, setTab] = useState<AppTab>('detect');
  const [modelReady, setModelReady] = useState(false);
  const [modelError, setModelError] = useState<string | null>(null);
  const [processing, setProcessing] = useState(false);
  const [enrolling, setEnrolling] = useState(false);
  const [embedderLoading, setEmbedderLoading] = useState(false);
  const [inputError, setInputError] = useState<string | null>(null);
  const [enrollError, setEnrollError] = useState<string | null>(null);
  const [enrollStatus, setEnrollStatus] = useState<string | null>(null);
  const [peopleActionStatus, setPeopleActionStatus] = useState<string | null>(
    null,
  );
  const [image, setImage] = useState<LoadedImage | null>(null);
  const [rawDetections, setRawDetections] = useState<FaceDetection[]>([]);
  const [scoreThreshold, setScoreThreshold] = useState(SCORE_THRESHOLD_DEFAULT);
  const [matchThreshold, setMatchThreshold] = useState(MATCH_THRESHOLD_DEFAULT);
  const [hasResult, setHasResult] = useState(false);
  const [faceEmbeddings, setFaceEmbeddings] = useState<StoredFaceEmbedding[]>(
    [],
  );
  const [recognizedCount, setRecognizedCount] = useState(0);
  const [people, setPeople] = useState<GalleryPerson[]>([]);
  const [galleryError, setGalleryError] = useState<string | null>(null);
  const requestIdRef = useRef(0);
  const enrollIdRef = useRef(0);
  const sourceFileRef = useRef<File | null>(null);
  const prevUsableRef = useRef(0);

  const usableCount = useMemo(() => countUsablePeople(people), [people]);
  const staleCount = useMemo(
    () => people.filter((p) => p.modelId !== MODEL_ID).length,
    [people],
  );

  const refreshGallery = useCallback(async () => {
    try {
      const listed = await listPeople();
      setPeople(listed);
      setGalleryError(null);
    } catch (err: unknown) {
      console.error(err);
      setPeople([]);
      setGalleryError(galleryUserMessage(err));
    }
  }, []);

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
    let cancelled = false;
    listPeople()
      .then((listed) => {
        if (!cancelled) {
          setPeople(listed);
          setGalleryError(null);
        }
      })
      .catch((err: unknown) => {
        console.error(err);
        if (!cancelled) {
          setPeople([]);
          setGalleryError(galleryUserMessage(err));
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

  const matchCandidates = useMemo(
    () => candidatesFromGallery(people),
    [people],
  );

  const labelsByKey = useMemo(() => {
    const map = new Map<string, FaceLabel>();
    if (matchCandidates.length === 0) {
      return map;
    }
    const embeddingByKey = new Map(
      faceEmbeddings.map((item) => [item.key, item.embedding]),
    );
    for (const face of faces) {
      const key = faceKey(face);
      if (isFaceTooSmall(face)) {
        map.set(key, { label: TOO_SMALL_LABEL });
        continue;
      }
      const embedding = embeddingByKey.get(key);
      if (!embedding) {
        map.set(key, { label: 'Unknown', score: 0 });
        continue;
      }
      const result = matchEmbedding(
        embedding,
        matchCandidates,
        matchThreshold,
      );
      map.set(key, { label: result.label, score: result.score });
    }
    return map;
  }, [faces, faceEmbeddings, matchCandidates, matchThreshold]);

  const emptyGalleryHint =
    'Add people in the People tab to recognise them.';

  const resultHint = useMemo(() => {
    if (!hasResult) {
      return undefined;
    }
    if (usableCount === 0) {
      return emptyGalleryHint;
    }
    if (faces.length > MAX_RECOGNIZE_FACES) {
      return `Recognising the ${MAX_RECOGNIZE_FACES} largest faces (${faces.length} detected). Similarity is not proof of identity.`;
    }
    if (recognizedCount > 0) {
      return 'Similarity is a cosine score, not a probability or proof of identity.';
    }
    return undefined;
  }, [hasResult, usableCount, faces.length, recognizedCount]);

  const status: AppStatus = useMemo(() => {
    if (tab === 'people') {
      if (enrollError) {
        return { kind: 'error', message: enrollError };
      }
      if (embedderLoading) {
        return { kind: 'embedder-loading' };
      }
      if (enrolling) {
        return { kind: 'enrolling' };
      }
      if (enrollStatus) {
        return { kind: 'result', count: 1, hint: enrollStatus };
      }
      return { kind: 'idle' };
    }

    if (modelError) {
      return { kind: 'error', message: modelError };
    }
    if (!modelReady) {
      return { kind: 'model-loading' };
    }
    if (inputError) {
      return { kind: 'error', message: inputError };
    }
    if (embedderLoading) {
      return { kind: 'embedder-loading' };
    }
    if (processing) {
      return { kind: 'processing' };
    }
    if (hasResult) {
      return { kind: 'result', count: faces.length, hint: resultHint };
    }
    return {
      kind: 'ready',
      hint: usableCount === 0 ? emptyGalleryHint : undefined,
    };
  }, [
    tab,
    enrollError,
    embedderLoading,
    enrolling,
    enrollStatus,
    modelError,
    modelReady,
    inputError,
    processing,
    hasResult,
    faces.length,
    resultHint,
    usableCount,
  ]);

  const ensureEmbedder = useCallback(async () => {
    setEmbedderLoading(true);
    try {
      await loadEmbedder();
    } finally {
      setEmbedderLoading(false);
    }
  }, []);

  /**
   * Embed every face in raw detections that passes SCORE_THRESHOLD_MIN
   * (detector slider floor), capped at MAX_RECOGNIZE_FACES largest, skipping
   * faces below the shared min height. Re-matching on gallery/threshold change
   * uses these stored embeddings without re-running the models.
   */
  const runRecognition = useCallback(
    async (
      bitmap: ImageBitmap,
      raw: FaceDetection[],
      gallery: GalleryPerson[],
      requestId: number,
    ) => {
      const usable = countUsablePeople(gallery);
      if (usable === 0) {
        if (requestId !== requestIdRef.current) {
          return;
        }
        setFaceEmbeddings([]);
        setRecognizedCount(0);
        return;
      }

      const atMin = filterDetections(raw, SCORE_THRESHOLD_MIN);
      const selected = selectFacesForRecognition(atMin);
      const embeddable = selected.filter((face) => !isFaceTooSmall(face));
      if (embeddable.length === 0) {
        if (requestId !== requestIdRef.current) {
          return;
        }
        setFaceEmbeddings([]);
        setRecognizedCount(0);
        return;
      }

      await ensureEmbedder();
      if (requestId !== requestIdRef.current) {
        return;
      }

      const tensors = embeddable.map((face) =>
        alignFaceFromImageBitmap(bitmap, face.landmarks),
      );
      const embeddings = await embedFaces(tensors);
      if (requestId !== requestIdRef.current) {
        return;
      }

      const stored: StoredFaceEmbedding[] = embeddable.map((face, i) => {
        const embedding = embeddings[i];
        if (!embedding) {
          throw new Error('Missing embedding for face');
        }
        return { key: faceKey(face), embedding };
      });
      setFaceEmbeddings(stored);
      setRecognizedCount(stored.length);
    },
    [ensureEmbedder],
  );

  const runDetection = useCallback(
    async (
      bitmap: ImageBitmap,
      threshold: number,
      gallery: GalleryPerson[],
      requestId: number,
    ) => {
      try {
        const result = await detectFaces(bitmap, threshold);
        if (requestId !== requestIdRef.current) {
          return;
        }
        setRawDetections(result.raw);
        setHasResult(true);
        setInputError(null);
        try {
          await runRecognition(bitmap, result.raw, gallery, requestId);
        } catch (err: unknown) {
          console.error(err);
          if (requestId !== requestIdRef.current) {
            return;
          }
          setFaceEmbeddings([]);
          setRecognizedCount(0);
          setInputError(EMBED_ERROR);
        }
      } catch (err: unknown) {
        console.error(err);
        if (requestId !== requestIdRef.current) {
          return;
        }
        setInputError(DETECT_ERROR);
        setRawDetections([]);
        setFaceEmbeddings([]);
        setRecognizedCount(0);
        setHasResult(false);
      }
    },
    [runRecognition],
  );

  /** Decode only — never creates an object URL (enrollment-safe). */
  const decodeImageFile = useCallback(async (file: File): Promise<{
    width: number;
    height: number;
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

    let bitmap: ImageBitmap | null = null;
    try {
      bitmap = await createImageBitmap(file);
      return {
        width: bitmap.width,
        height: bitmap.height,
        bitmap,
      };
    } catch (err: unknown) {
      if (bitmap) {
        bitmap.close();
      }
      throw new Error(DECODE_ERROR, { cause: err });
    }
  }, []);

  const onFile = useCallback(
    async (file: File) => {
      const requestId = ++requestIdRef.current;
      setProcessing(true);
      setInputError(null);
      setHasResult(false);
      setFaceEmbeddings([]);
      setRecognizedCount(0);
      sourceFileRef.current = null;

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
      let displayUrl: string | null = null;
      try {
        const decoded = await decodeImageFile(validation.file);
        if (requestId !== requestIdRef.current) {
          decoded.bitmap.close();
          return;
        }
        bitmap = decoded.bitmap;
        displayUrl = URL.createObjectURL(validation.file);
        sourceFileRef.current = validation.file;
        setImage({
          url: displayUrl,
          width: decoded.width,
          height: decoded.height,
        });
        displayUrl = null; // ownership transferred to image state
        await runDetection(decoded.bitmap, scoreThreshold, people, requestId);
      } catch (err: unknown) {
        if (displayUrl) {
          URL.revokeObjectURL(displayUrl);
        }
        if (requestId !== requestIdRef.current) {
          return;
        }
        const message =
          err instanceof Error ? err.message : DECODE_ERROR;
        setInputError(message);
        setHasResult(false);
        setRawDetections([]);
        setFaceEmbeddings([]);
        sourceFileRef.current = null;
      } finally {
        if (bitmap) {
          bitmap.close();
        }
        if (requestId === requestIdRef.current) {
          setProcessing(false);
        }
      }
    },
    [
      modelReady,
      modelError,
      decodeImageFile,
      runDetection,
      scoreThreshold,
      people,
    ],
  );

  const onEnroll = useCallback(
    async (rawName: string, file: File) => {
      const enrollId = ++enrollIdRef.current;
      setEnrolling(true);
      setEnrollError(null);
      setEnrollStatus(null);
      setPeopleActionStatus(null);

      const nameCheck = validatePersonName(rawName);
      if (!nameCheck.ok) {
        setEnrollError(nameCheck.message);
        setEnrolling(false);
        return;
      }

      const validation = validateImageFile(file);
      if (!validation.ok) {
        setEnrollError(validation.message);
        setEnrolling(false);
        return;
      }

      if (!modelReady || modelError) {
        setEnrollError('The face detector is not ready yet.');
        setEnrolling(false);
        return;
      }

      let bitmap: ImageBitmap | null = null;
      try {
        const decoded = await decodeImageFile(validation.file);
        if (enrollId !== enrollIdRef.current) {
          decoded.bitmap.close();
          return;
        }
        bitmap = decoded.bitmap;

        const detected = await detectFaces(bitmap, scoreThreshold);
        if (enrollId !== enrollIdRef.current) {
          return;
        }

        if (detected.faces.length === 0) {
          setEnrollError('No face found');
          return;
        }
        if (detected.faces.length > 1) {
          setEnrollError(
            `This photo has ${detected.faces.length} faces — use a photo with only this person`,
          );
          return;
        }

        const face = detected.faces[0];
        if (!face) {
          setEnrollError('No face found');
          return;
        }
        if (isFaceTooSmall(face)) {
          setEnrollError('Face too small');
          return;
        }

        await ensureEmbedder();
        if (enrollId !== enrollIdRef.current) {
          return;
        }

        const tensor = alignFaceFromImageBitmap(bitmap, face.landmarks);
        const embedding = await embedFace(tensor);
        if (enrollId !== enrollIdRef.current) {
          return;
        }

        await addEmbeddingForName(nameCheck.name, embedding);
        if (enrollId !== enrollIdRef.current) {
          return;
        }
        await refreshGallery();
        if (enrollId !== enrollIdRef.current) {
          return;
        }
        setEnrollStatus(`Saved a photo for ${nameCheck.name}.`);
      } catch (err: unknown) {
        console.error(err);
        if (enrollId !== enrollIdRef.current) {
          return;
        }
        setEnrollError(
          err instanceof GalleryError
            ? err.message
            : err instanceof Error
              ? err.message
              : ENROLL_ERROR,
        );
      } finally {
        if (bitmap) {
          bitmap.close();
        }
        if (enrollId === enrollIdRef.current) {
          setEnrolling(false);
        }
      }
    },
    [
      modelReady,
      modelError,
      decodeImageFile,
      scoreThreshold,
      ensureEmbedder,
      refreshGallery,
    ],
  );

  // Gallery empty → non-empty while a detect result is showing: embed now
  // (lazy-load model) from the retained upload file, or ask to re-upload.
  useEffect(() => {
    const prev = prevUsableRef.current;
    prevUsableRef.current = usableCount;
    if (!(prev === 0 && usableCount > 0)) {
      return;
    }
    if (!hasResult || rawDetections.length === 0) {
      return;
    }
    if (faceEmbeddings.length > 0) {
      return;
    }

    const file = sourceFileRef.current;
    if (!file) {
      setInputError(REUPLOAD_FOR_RECOGNITION);
      return;
    }

    const requestId = ++requestIdRef.current;
    let cancelled = false;
    let bitmap: ImageBitmap | null = null;

    void (async () => {
      setProcessing(true);
      setInputError(null);
      try {
        const decoded = await decodeImageFile(file);
        if (cancelled || requestId !== requestIdRef.current) {
          decoded.bitmap.close();
          return;
        }
        bitmap = decoded.bitmap;
        await runRecognition(bitmap, rawDetections, people, requestId);
      } catch (err: unknown) {
        console.error(err);
        if (!cancelled && requestId === requestIdRef.current) {
          setFaceEmbeddings([]);
          setRecognizedCount(0);
          setInputError(
            err instanceof Error ? err.message : REUPLOAD_FOR_RECOGNITION,
          );
        }
      } finally {
        if (bitmap) {
          bitmap.close();
        }
        if (!cancelled && requestId === requestIdRef.current) {
          setProcessing(false);
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [
    usableCount,
    hasResult,
    rawDetections,
    faceEmbeddings.length,
    people,
    decodeImageFile,
    runRecognition,
  ]);

  const onDeletePerson = useCallback(
    (id: string, displayName: string) => {
      if (
        !window.confirm(
          `Delete ${displayName} and all of their face data from this browser?`,
        )
      ) {
        return;
      }
      void (async () => {
        try {
          await deletePerson(id);
          await refreshGallery();
          setEnrollError(null);
          setEnrollStatus(null);
          setPeopleActionStatus(`Removed ${displayName}.`);
        } catch (err: unknown) {
          console.error(err);
          setGalleryError(galleryUserMessage(err));
        }
      })();
    },
    [refreshGallery],
  );

  const onForgetEveryone = useCallback(() => {
    if (
      !window.confirm(
        'Forget everyone? This permanently deletes all enrolled face data in this browser.',
      )
    ) {
      return;
    }
    void (async () => {
      try {
        await clearGallery();
        await refreshGallery();
        setFaceEmbeddings([]);
        setRecognizedCount(0);
        setEnrollError(null);
        setEnrollStatus(null);
        setPeopleActionStatus('Removed everyone from this browser.');
      } catch (err: unknown) {
        console.error(err);
        setGalleryError(galleryUserMessage(err));
      }
    })();
  }, [refreshGallery]);

  return (
    <div className="app">
      <Header />
      <main className="app-main">
        <AppTabs value={tab} onChange={setTab} />
        <StatusMessage status={status} />

        {tab === 'detect' ? (
          <section
            role="tabpanel"
            id="panel-detect"
            aria-labelledby="tab-detect"
            className="detect-panel"
          >
            <ImageDropzone
              disabled={!modelReady || Boolean(modelError) || processing || embedderLoading}
              onFile={(file) => {
                void onFile(file);
              }}
            />
            <ScoreSlider
              value={scoreThreshold}
              onChange={setScoreThreshold}
              disabled={!hasResult || processing}
            />
            {usableCount > 0 ? (
              <MatchThresholdSlider
                value={matchThreshold}
                onChange={setMatchThreshold}
                disabled={!hasResult || processing || faceEmbeddings.length === 0}
              />
            ) : null}
            {image && hasResult ? (
              <>
                <FaceOverlay
                  imageUrl={image.url}
                  imageWidth={image.width}
                  imageHeight={image.height}
                  faces={faces}
                  labelsByKey={usableCount > 0 ? labelsByKey : undefined}
                />
                <FaceScoreList
                  faces={faces}
                  labelsByKey={usableCount > 0 ? labelsByKey : undefined}
                  recognitionEnabled={usableCount > 0}
                />
              </>
            ) : null}
          </section>
        ) : (
          <PeoplePanel
            people={people}
            staleCount={staleCount}
            galleryError={galleryError}
            actionStatus={peopleActionStatus}
            busy={enrolling || embedderLoading || !modelReady}
            onEnroll={(name, file) => {
              void onEnroll(name, file);
            }}
            onDeletePerson={onDeletePerson}
            onForgetEveryone={onForgetEveryone}
          />
        )}
      </main>
    </div>
  );
}
