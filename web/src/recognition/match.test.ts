import { describe, expect, it } from 'vitest';

import { EMBEDDING_DIM, MODEL_ID } from './constants';
import type { GalleryPerson } from './gallery';
import {
  candidatesFromGallery,
  cosineSimilarity,
  l2Normalize,
  matchEmbedding,
} from './match';

function unit(at: number, value = 1): Float32Array {
  const v = new Float32Array(EMBEDDING_DIM);
  v[at] = value;
  return l2Normalize(v);
}

function person(
  partial: Partial<GalleryPerson> & Pick<GalleryPerson, 'id' | 'displayName'>,
): GalleryPerson {
  return {
    embeddings: [],
    createdAt: 1,
    modelId: MODEL_ID,
    ...partial,
  };
}

describe('matchEmbedding', () => {
  it('returns Unknown for an empty gallery', () => {
    const result = matchEmbedding(unit(0), [], 0.4);
    expect(result).toEqual({ label: 'Unknown', personId: null, score: 0 });
  });

  it('matches at the threshold boundary (score === threshold)', () => {
    const query = unit(0);
    const candidates = [
      {
        id: 'a',
        displayName: 'Ada',
        embeddings: [unit(0)],
      },
    ];
    // identical → cosine 1.0; use a query that yields exactly 0.4 via threshold check
    const exact = matchEmbedding(query, candidates, 1.0);
    expect(exact.label).toBe('Ada');
    expect(exact.score).toBeCloseTo(1, 6);

    const atBoundary = matchEmbedding(query, candidates, 1.0);
    expect(atBoundary.label).toBe('Ada');

    const below = matchEmbedding(query, candidates, 1.0001);
    expect(below.label).toBe('Unknown');
    expect(below.personId).toBeNull();
    expect(below.score).toBeCloseTo(1, 6);
  });

  it('uses max cosine across multiple embeddings per person', () => {
    const query = unit(0);
    const candidates = [
      {
        id: 'a',
        displayName: 'Ada',
        embeddings: [unit(3), unit(0)],
      },
      {
        id: 'b',
        displayName: 'Bea',
        embeddings: [unit(1)],
      },
    ];
    const result = matchEmbedding(query, candidates, 0.4);
    expect(result.label).toBe('Ada');
    expect(result.personId).toBe('a');
    expect(result.score).toBeCloseTo(1, 6);
  });

  it('excludes MODEL_ID mismatches from candidates', () => {
    const people = [
      person({
        id: 'old',
        displayName: 'Old',
        modelId: 'not-current',
        embeddings: [unit(0)],
      }),
      person({
        id: 'new',
        displayName: 'New',
        embeddings: [unit(1)],
      }),
    ];
    const candidates = candidatesFromGallery(people);
    expect(candidates).toHaveLength(1);
    expect(candidates[0]?.id).toBe('new');

    const result = matchEmbedding(unit(0), candidates, 0.1);
    // Best remaining is orthogonal → score 0 → Unknown
    expect(result.label).toBe('Unknown');
  });
});

describe('cosineSimilarity', () => {
  it('is 1 for identical directions and 0 for orthogonal', () => {
    expect(cosineSimilarity(unit(0), unit(0))).toBeCloseTo(1, 6);
    expect(cosineSimilarity(unit(0), unit(1))).toBeCloseTo(0, 6);
  });
});
