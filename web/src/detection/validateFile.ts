import { ACCEPTED_MIME_TYPES, MAX_FILE_BYTES } from './constants';

export type FileValidationResult =
  | { ok: true; file: File }
  | { ok: false; message: string };

const ACCEPTED = new Set<string>(ACCEPTED_MIME_TYPES);

function extensionLooksAccepted(name: string): boolean {
  const lower = name.toLowerCase();
  return (
    lower.endsWith('.jpg') ||
    lower.endsWith('.jpeg') ||
    lower.endsWith('.png') ||
    lower.endsWith('.webp')
  );
}

/**
 * Validate an image file for local face detection: type and size only.
 * Decode/corrupt checks happen when the browser loads the image.
 */
export function validateImageFile(file: File): FileValidationResult {
  if (file.size > MAX_FILE_BYTES) {
    return {
      ok: false,
      message: `File is too large (${formatBytes(file.size)}). Maximum size is ${MAX_FILE_BYTES / (1024 * 1024)} MB.`,
    };
  }

  const mimeOk = file.type !== '' && ACCEPTED.has(file.type);
  const extOk = extensionLooksAccepted(file.name);
  if (!mimeOk && !extOk) {
    return {
      ok: false,
      message:
        'Unsupported file type. Please choose a JPEG, PNG, or WebP image.',
    };
  }

  // Empty MIME with accepted extension: allow; decode will catch corruption.
  if (file.type !== '' && !ACCEPTED.has(file.type)) {
    return {
      ok: false,
      message:
        'Unsupported file type. Please choose a JPEG, PNG, or WebP image.',
    };
  }

  return { ok: true, file };
}

function formatBytes(bytes: number): string {
  const mb = bytes / (1024 * 1024);
  return `${mb.toFixed(1)} MB`;
}