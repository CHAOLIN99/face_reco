import { EMBEDDING_DIM, MATCH_THRESHOLD_DEFAULT, MODEL_ID } from './constants';
import type { GalleryPerson } from './gallery';

export interface MatchCandidate {
  id: string;
  displayName: string;
  /** Embeddings for this person that belong to the current MODEL_ID. */
  embeddings: readonly Float32Array[];
}

export interface MatchResult {
  /** Best person display name, or "Unknown" when below threshold / empty gallery. */
  label: string;
  personId: string | null;
  /** Cosine similarity in [-1, 1]. Not a probability or proof of identity. */
  score: number;
}

/** L2-normalise a vector in place into a new Float32Array. */
export function l2Normalize(v: Float32Array): Float32Array {
  if (v.length !== EMBEDDING_DIM) {
    throw new Error(`Expected ${EMBEDDING_DIM}-D embedding, got ${v.length}`);
  }
  let sumSq = 0;
  for (let i = 0; i < v.length; i += 1) {
    const x = v[i] ?? 0;
    sumSq += x * x;
  }
  const inv = 1 / Math.max(Math.sqrt(sumSq), 1e-12);
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i += 1) {
    out[i] = (v[i] ?? 0) * inv;
  }
  return out;
}

/** Cosine similarity of two embeddings (L2-normalised first). */
export function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  const an = l2Normalize(a);
  const bn = l2Normalize(b);
  let dot = 0;
  for (let i = 0; i < an.length; i += 1) {
    dot += (an[i] ?? 0) * (bn[i] ?? 0);
  }
  return dot;
}

/**
 * Build match candidates from gallery people, dropping entries whose model
 * SHA does not match the currently shipped embedder.
 */
export function candidatesFromGallery(
  people: readonly GalleryPerson[],
  modelId: string = MODEL_ID,
): MatchCandidate[] {
  const out: MatchCandidate[] = [];
  for (const person of people) {
    if (person.modelId !== modelId) {
      continue;
    }
    if (person.embeddings.length === 0) {
      continue;
    }
    out.push({
      id: person.id,
      displayName: person.displayName,
      embeddings: person.embeddings,
    });
  }
  return out;
}

/**
 * Person score = max cosine over that person's stored embeddings.
 * Best person wins if score ≥ threshold; otherwise "Unknown".
 */
export function matchEmbedding(
  query: Float32Array,
  candidates: readonly MatchCandidate[],
  threshold: number = MATCH_THRESHOLD_DEFAULT,
): MatchResult {
  if (candidates.length === 0) {
    return { label: 'Unknown', personId: null, score: 0 };
  }

  let bestId: string | null = null;
  let bestName = 'Unknown';
  let bestScore = -Infinity;

  for (const person of candidates) {
    let personScore = -Infinity;
    for (const emb of person.embeddings) {
      const s = cosineSimilarity(query, emb);
      if (s > personScore) {
        personScore = s;
      }
    }
    if (personScore > bestScore) {
      bestScore = personScore;
      bestId = person.id;
      bestName = person.displayName;
    }
  }

  if (bestScore >= threshold && bestId !== null) {
    return { label: bestName, personId: bestId, score: bestScore };
  }
  return {
    label: 'Unknown',
    personId: null,
    score: Number.isFinite(bestScore) ? bestScore : 0,
  };
}
