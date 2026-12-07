import {
  GALLERY_DB_NAME,
  GALLERY_DB_VERSION,
  GALLERY_STORE,
  MODEL_ID,
  PERSON_NAME_MAX,
  PERSON_NAME_MIN,
} from './constants';

export interface GalleryPerson {
  id: string;
  displayName: string;
  embeddings: Float32Array[];
  createdAt: number;
  modelId: string;
}

/** Stored shape in IndexedDB (structured-cloneable). */
interface StoredPerson {
  id: string;
  displayName: string;
  embeddings: ArrayBuffer[];
  createdAt: number;
  modelId: string;
}

export type GalleryErrorCode =
  | 'unavailable'
  | 'blocked'
  | 'quota'
  | 'unknown';

export class GalleryError extends Error {
  readonly code: GalleryErrorCode;

  constructor(code: GalleryErrorCode, message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = 'GalleryError';
    this.code = code;
  }
}

const BLOCKED_WAIT_MS = 5000;

/** Connections opened by this module that have not yet been closed. */
const openConnections = new Set<IDBDatabase>();

function normalizePersonName(raw: string): string {
  return raw.trim();
}

export function validatePersonName(raw: string):
  | { ok: true; name: string }
  | { ok: false; message: string } {
  const name = normalizePersonName(raw);
  if (name.length < PERSON_NAME_MIN || name.length > PERSON_NAME_MAX) {
    return {
      ok: false,
      message: `Name must be ${PERSON_NAME_MIN}–${PERSON_NAME_MAX} characters after trimming.`,
    };
  }
  return { ok: true, name };
}

function isIndexedDbAvailable(): boolean {
  try {
    return typeof indexedDB !== 'undefined' && indexedDB !== null;
  } catch {
    return false;
  }
}

function mapIdbError(err: unknown, fallback: string): GalleryError {
  if (err instanceof GalleryError) {
    return err;
  }
  const name =
    err && typeof err === 'object' && 'name' in err
      ? String((err as { name: unknown }).name)
      : '';
  const message =
    err instanceof Error && err.message
      ? err.message
      : fallback;

  if (name === 'QuotaExceededError') {
    return new GalleryError(
      'quota',
      'Browser storage is full. Free space or delete enrolled people, then try again.',
      { cause: err },
    );
  }
  if (
    name === 'InvalidStateError' ||
    name === 'SecurityError' ||
    /blocked|denied|security/i.test(message)
  ) {
    return new GalleryError(
      'blocked',
      'Browser storage is blocked. Face detection still works; enrollment needs IndexedDB.',
      { cause: err },
    );
  }
  return new GalleryError('unknown', fallback, { cause: err });
}

function blockedGalleryError(): GalleryError {
  return new GalleryError(
    'blocked',
    'Browser storage is blocked. Face detection still works; enrollment needs IndexedDB.',
  );
}

function trackConnection(db: IDBDatabase): void {
  openConnections.add(db);
  db.onversionchange = () => {
    closeConnection(db);
  };
}

function closeConnection(db: IDBDatabase): void {
  if (!openConnections.has(db)) {
    return;
  }
  openConnections.delete(db);
  try {
    db.close();
  } catch {
    // Ignore close errors; deleteDatabase / reopen will recover.
  }
}

function closeAllTrackedConnections(): void {
  for (const db of [...openConnections]) {
    closeConnection(db);
  }
}

/**
 * After onblocked, keep waiting for the existing onsuccess/onerror handlers.
 * IndexedDB often fires onblocked first, then succeeds once other connections
 * close — so we must not reject immediately. Fail only if neither arrives
 * within BLOCKED_WAIT_MS.
 */
function waitThroughBlocked(
  request: IDBOpenDBRequest | IDBRequest,
  onTimeout: () => void,
): void {
  const timer = setTimeout(onTimeout, BLOCKED_WAIT_MS);
  const clear = () => {
    clearTimeout(timer);
  };

  const prevSuccess = request.onsuccess;
  const prevError = request.onerror;

  request.onsuccess = (ev) => {
    clear();
    if (typeof prevSuccess === 'function') {
      prevSuccess.call(request, ev);
    }
  };
  request.onerror = (ev) => {
    clear();
    if (typeof prevError === 'function') {
      prevError.call(request, ev);
    }
  };
}

function openDatabase(): Promise<IDBDatabase> {
  if (!isIndexedDbAvailable()) {
    return Promise.reject(
      new GalleryError(
        'unavailable',
        'Browser storage (IndexedDB) is not available. Face detection still works; enrollment needs storage.',
      ),
    );
  }

  return new Promise((resolve, reject) => {
    let settled = false;
    const succeed = (db: IDBDatabase) => {
      if (settled) return;
      settled = true;
      resolve(db);
    };
    const fail = (err: unknown) => {
      if (settled) return;
      settled = true;
      reject(mapIdbError(err, 'Could not open face gallery storage.'));
    };

    let request: IDBOpenDBRequest;
    try {
      request = indexedDB.open(GALLERY_DB_NAME, GALLERY_DB_VERSION);
    } catch (err: unknown) {
      fail(err);
      return;
    }

    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(GALLERY_STORE)) {
        const store = db.createObjectStore(GALLERY_STORE, { keyPath: 'id' });
        store.createIndex('displayName', 'displayName', { unique: false });
      }
    };

    request.onsuccess = () => {
      const db = request.result;
      trackConnection(db);
      succeed(db);
    };

    request.onerror = () => {
      fail(request.error);
    };

    request.onblocked = () => {
      // Version upgrade blocked by other connections; wait for success/error.
      waitThroughBlocked(request, () => {
        fail(blockedGalleryError());
      });
    };
  });
}

function withStore<T>(
  mode: IDBTransactionMode,
  fn: (store: IDBObjectStore) => Promise<T> | T,
): Promise<T> {
  return openDatabase().then((db) => {
    const release = () => {
      closeConnection(db);
    };

    return new Promise<T>((resolve, reject) => {
      let settled = false;
      const fail = (err: unknown) => {
        if (settled) return;
        settled = true;
        release();
        reject(mapIdbError(err, 'Face gallery storage failed.'));
      };
      const ok = (value: T) => {
        if (settled) return;
        settled = true;
        release();
        resolve(value);
      };

      let tx: IDBTransaction;
      try {
        tx = db.transaction(GALLERY_STORE, mode);
      } catch (err: unknown) {
        fail(err);
        return;
      }

      let result: T;
      let workFinished = false;
      let completeSeen = false;

      // Attach settlement handlers before any request work so a sync-complete
      // transaction cannot leave the promise hanging.
      tx.oncomplete = () => {
        completeSeen = true;
        if (workFinished) {
          ok(result);
        }
      };
      tx.onerror = () => {
        fail(tx.error);
      };
      tx.onabort = () => {
        fail(tx.error ?? new Error('Gallery transaction aborted'));
      };

      try {
        const store = tx.objectStore(GALLERY_STORE);
        Promise.resolve()
          .then(() => fn(store))
          .then((value) => {
            result = value;
            workFinished = true;
            if (completeSeen) {
              ok(result);
            }
          })
          .catch(fail);
      } catch (err: unknown) {
        fail(err);
      }
    });
  });
}

function requestToPromise<T>(request: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => {
      resolve(request.result);
    };
    request.onerror = () => {
      reject(request.error ?? new Error('IndexedDB request failed'));
    };
  });
}

function embeddingToBuffer(embedding: Float32Array): ArrayBuffer {
  const copy = new Float32Array(embedding);
  return copy.buffer;
}

function toStored(person: GalleryPerson): StoredPerson {
  return {
    id: person.id,
    displayName: person.displayName,
    embeddings: person.embeddings.map(embeddingToBuffer),
    createdAt: person.createdAt,
    modelId: person.modelId,
  };
}

function fromStored(raw: StoredPerson): GalleryPerson {
  return {
    id: raw.id,
    displayName: raw.displayName,
    embeddings: raw.embeddings.map((buf) => new Float32Array(buf.slice(0))),
    createdAt: raw.createdAt,
    modelId: raw.modelId,
  };
}

function newPersonId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `person-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

/** Load all people. Callers must exclude MODEL_ID mismatches from matching. */
export async function listPeople(): Promise<GalleryPerson[]> {
  return withStore('readonly', async (store) => {
    const rows = await requestToPromise(store.getAll());
    if (!Array.isArray(rows)) {
      return [];
    }
    return rows.map((row) => fromStored(row as StoredPerson));
  });
}

/**
 * Add an embedding for a person. If a person with the same trimmed display
 * name already exists (and matches MODEL_ID), append; otherwise create.
 * Returns the person record after the write.
 */
export async function addEmbeddingForName(
  displayName: string,
  embedding: Float32Array,
  modelId: string = MODEL_ID,
): Promise<GalleryPerson> {
  const validated = validatePersonName(displayName);
  if (!validated.ok) {
    throw new GalleryError('unknown', validated.message);
  }
  const name = validated.name;
  const embCopy = new Float32Array(embedding);

  return withStore('readwrite', async (store) => {
    const rows = await requestToPromise(store.getAll());
    const people = Array.isArray(rows)
      ? rows.map((row) => fromStored(row as StoredPerson))
      : [];

    const existing = people.find(
      (p) => p.displayName === name && p.modelId === modelId,
    );

    if (existing) {
      const updated: GalleryPerson = {
        ...existing,
        embeddings: [...existing.embeddings, embCopy],
      };
      await requestToPromise(store.put(toStored(updated)));
      return updated;
    }

    const created: GalleryPerson = {
      id: newPersonId(),
      displayName: name,
      embeddings: [embCopy],
      createdAt: Date.now(),
      modelId,
    };
    await requestToPromise(store.add(toStored(created)));
    return created;
  });
}

export async function deletePerson(id: string): Promise<void> {
  await withStore('readwrite', async (store) => {
    await requestToPromise(store.delete(id));
  });
}

/**
 * Permanently delete the gallery database. Closes tracked connections first.
 * Subsequent list/add calls reopen lazily (onupgradeneeded recreates the store).
 */
export async function clearGallery(): Promise<void> {
  if (!isIndexedDbAvailable()) {
    throw new GalleryError(
      'unavailable',
      'Browser storage (IndexedDB) is not available. Face detection still works; enrollment needs storage.',
    );
  }

  closeAllTrackedConnections();

  await new Promise<void>((resolve, reject) => {
    let settled = false;
    const succeed = () => {
      if (settled) return;
      settled = true;
      resolve();
    };
    const fail = (err: unknown) => {
      if (settled) return;
      settled = true;
      reject(mapIdbError(err, 'Could not delete face gallery storage.'));
    };

    let request: IDBOpenDBRequest;
    try {
      request = indexedDB.deleteDatabase(GALLERY_DB_NAME);
    } catch (err: unknown) {
      fail(err);
      return;
    }

    request.onsuccess = () => {
      succeed();
    };
    request.onerror = () => {
      fail(request.error);
    };
    request.onblocked = () => {
      // Close again in case a late connection appeared; success may still follow.
      closeAllTrackedConnections();
      waitThroughBlocked(request, () => {
        fail(blockedGalleryError());
      });
    };
  });
}

export function countUsablePeople(
  people: readonly GalleryPerson[],
  modelId: string = MODEL_ID,
): number {
  return people.filter((p) => p.modelId === modelId && p.embeddings.length > 0)
    .length;
}
