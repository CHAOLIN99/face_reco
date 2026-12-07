import 'fake-indexeddb/auto';

import { beforeEach, describe, expect, it } from 'vitest';

import {
  EMBEDDING_DIM,
  GALLERY_DB_NAME,
  GALLERY_DB_VERSION,
  MODEL_ID,
} from './constants';
import {
  addEmbeddingForName,
  clearGallery,
  deletePerson,
  listPeople,
} from './gallery';

function emb(fill: number): Float32Array {
  const v = new Float32Array(EMBEDDING_DIM);
  v.fill(fill);
  return v;
}

describe('gallery IndexedDB', () => {
  beforeEach(async () => {
    await clearGallery().catch(() => {
      // First run: DB may not exist yet.
    });
    // Ensure a clean DB between tests.
    await new Promise<void>((resolve, reject) => {
      const req = indexedDB.deleteDatabase(GALLERY_DB_NAME);
      req.onsuccess = () => resolve();
      req.onerror = () => reject(req.error);
      req.onblocked = () => resolve();
    });
  });

  it('adds, lists, appends, deletes, and clears people', async () => {
    const first = await addEmbeddingForName('Ada', emb(0.1));
    expect(first.displayName).toBe('Ada');
    expect(first.modelId).toBe(MODEL_ID);
    expect(first.embeddings).toHaveLength(1);

    const listed = await listPeople();
    expect(listed).toHaveLength(1);
    expect(listed[0]?.displayName).toBe('Ada');
    expect(listed[0]?.embeddings[0]?.[0]).toBeCloseTo(0.1, 5);

    const second = await addEmbeddingForName('Ada', emb(0.2));
    expect(second.id).toBe(first.id);
    expect(second.embeddings).toHaveLength(2);

    await addEmbeddingForName('Bea', emb(0.3));
    expect(await listPeople()).toHaveLength(2);

    await deletePerson(first.id);
    const afterDelete = await listPeople();
    expect(afterDelete).toHaveLength(1);
    expect(afterDelete[0]?.displayName).toBe('Bea');

    await clearGallery();
    expect(await listPeople()).toHaveLength(0);
  });

  it('forget everyone deletes the database and reopen works', async () => {
    await addEmbeddingForName('Ada', emb(0.1));
    expect(await listPeople()).toHaveLength(1);

    await clearGallery();

    // Database should be gone; opening via listPeople recreates an empty store.
    const dbs =
      typeof indexedDB.databases === 'function'
        ? await indexedDB.databases()
        : null;
    if (dbs) {
      expect(dbs.some((d) => d.name === GALLERY_DB_NAME)).toBe(false);
    }

    expect(await listPeople()).toHaveLength(0);
    await addEmbeddingForName('Bea', emb(0.2));
    const listed = await listPeople();
    expect(listed).toHaveLength(1);
    expect(listed[0]?.displayName).toBe('Bea');
  });

  it('rejects empty names', async () => {
    await expect(addEmbeddingForName('   ', emb(0))).rejects.toThrow(/name/i);
  });

  it('clearGallery succeeds after overlapping gallery operations', async () => {
    await addEmbeddingForName('Ada', emb(0.1));

    await Promise.all([
      addEmbeddingForName('Bea', emb(0.2)),
      listPeople(),
      listPeople(),
    ]);

    await clearGallery();

    const dbs =
      typeof indexedDB.databases === 'function'
        ? await indexedDB.databases()
        : null;
    if (dbs) {
      expect(dbs.some((d) => d.name === GALLERY_DB_NAME)).toBe(false);
    } else {
      expect(await listPeople()).toHaveLength(0);
    }

    await addEmbeddingForName('Cara', emb(0.3));
    const listed = await listPeople();
    expect(listed).toHaveLength(1);
    expect(listed[0]?.displayName).toBe('Cara');
  });

  it('clearGallery succeeds when an external connection closes on versionchange', async () => {
    await addEmbeddingForName('Ada', emb(0.1));

    const external = await new Promise<IDBDatabase>((resolve, reject) => {
      const req = indexedDB.open(GALLERY_DB_NAME, GALLERY_DB_VERSION);
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
    external.onversionchange = () => {
      external.close();
    };

    await clearGallery();

    const dbs =
      typeof indexedDB.databases === 'function'
        ? await indexedDB.databases()
        : null;
    if (dbs) {
      expect(dbs.some((d) => d.name === GALLERY_DB_NAME)).toBe(false);
    }

    expect(await listPeople()).toHaveLength(0);
    await addEmbeddingForName('Bea', emb(0.2));
    expect(await listPeople()).toHaveLength(1);
  });
});
