export interface ImageDimensions {
  width: number;
  height: number;
}

const HEADER_BYTES = 1024 * 1024;

/**
 * Read width/height from PNG / JPEG / WebP headers without decoding pixels.
 * Returns null when the format is unknown or the header is truncated/corrupt.
 */
export function parseImageDimensions(
  bytes: Uint8Array,
): ImageDimensions | null {
  if (bytes.length < 24) {
    return null;
  }
  if (isPng(bytes)) {
    return parsePng(bytes);
  }
  if (isJpeg(bytes)) {
    return parseJpeg(bytes);
  }
  if (isWebp(bytes)) {
    return parseWebp(bytes);
  }
  return null;
}

/** Read only the first 1 MB of a file and parse image dimensions from the header. */
export async function readImageDimensions(
  file: Blob,
): Promise<ImageDimensions | null> {
  const header = new Uint8Array(await file.slice(0, HEADER_BYTES).arrayBuffer());
  return parseImageDimensions(header);
}

function isPng(bytes: Uint8Array): boolean {
  return (
    bytes[0] === 0x89 &&
    bytes[1] === 0x50 &&
    bytes[2] === 0x4e &&
    bytes[3] === 0x47 &&
    bytes[4] === 0x0d &&
    bytes[5] === 0x0a &&
    bytes[6] === 0x1a &&
    bytes[7] === 0x0a
  );
}

function parsePng(bytes: Uint8Array): ImageDimensions | null {
  // IHDR: length(4) + type(4) starts at offset 8; width/height follow.
  if (bytes.length < 24) {
    return null;
  }
  if (
    bytes[12] !== 0x49 ||
    bytes[13] !== 0x48 ||
    bytes[14] !== 0x44 ||
    bytes[15] !== 0x52
  ) {
    return null;
  }
  const width = readUint32Be(bytes, 16);
  const height = readUint32Be(bytes, 20);
  return positiveDims(width, height);
}

function isJpeg(bytes: Uint8Array): boolean {
  return bytes[0] === 0xff && bytes[1] === 0xd8;
}

function parseJpeg(bytes: Uint8Array): ImageDimensions | null {
  let offset = 2;
  while (offset + 1 < bytes.length) {
    if (bytes[offset] !== 0xff) {
      return null;
    }
    // Skip fill bytes (FF FF …)
    while (offset < bytes.length && bytes[offset] === 0xff) {
      offset += 1;
    }
    if (offset >= bytes.length) {
      return null;
    }
    const marker = bytes[offset];
    if (marker === undefined) {
      return null;
    }
    offset += 1;

    // Markers without a length field.
    if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd9)) {
      if (marker === 0xd9) {
        return null;
      }
      continue;
    }

    if (offset + 1 >= bytes.length) {
      return null;
    }
    const segmentLength = readUint16Be(bytes, offset);
    if (segmentLength < 2) {
      return null;
    }

    // SOF0 / SOF1 / SOF2 carry height then width after precision.
    if (marker === 0xc0 || marker === 0xc1 || marker === 0xc2) {
      if (offset + 6 >= bytes.length) {
        return null;
      }
      const height = readUint16Be(bytes, offset + 3);
      const width = readUint16Be(bytes, offset + 5);
      return positiveDims(width, height);
    }

    offset += segmentLength;
  }
  return null;
}

function isWebp(bytes: Uint8Array): boolean {
  return (
    bytes.length >= 16 &&
    bytes[0] === 0x52 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x46 &&
    bytes[3] === 0x46 &&
    bytes[8] === 0x57 &&
    bytes[9] === 0x45 &&
    bytes[10] === 0x42 &&
    bytes[11] === 0x50
  );
}

function parseWebp(bytes: Uint8Array): ImageDimensions | null {
  let offset = 12;
  while (offset + 8 <= bytes.length) {
    const tag0 = bytes[offset];
    const tag1 = bytes[offset + 1];
    const tag2 = bytes[offset + 2];
    const tag3 = bytes[offset + 3];
    if (
      tag0 === undefined ||
      tag1 === undefined ||
      tag2 === undefined ||
      tag3 === undefined
    ) {
      return null;
    }
    const chunkSize = readUint32Le(bytes, offset + 4);
    const dataStart = offset + 8;
    const dataEnd = dataStart + chunkSize;
    if (dataEnd > bytes.length) {
      return null;
    }

    if (tag0 === 0x56 && tag1 === 0x50 && tag2 === 0x38 && tag3 === 0x58) {
      // VP8X: width-1 / height-1 as 24-bit little-endian at bytes 4..9 of payload.
      if (chunkSize < 10) {
        return null;
      }
      const width = readUint24Le(bytes, dataStart + 4) + 1;
      const height = readUint24Le(bytes, dataStart + 7) + 1;
      return positiveDims(width, height);
    }

    if (tag0 === 0x56 && tag1 === 0x50 && tag2 === 0x38 && tag3 === 0x20) {
      // VP8 lossy keyframe.
      return parseVp8(bytes, dataStart, chunkSize);
    }

    if (tag0 === 0x56 && tag1 === 0x50 && tag2 === 0x38 && tag3 === 0x4c) {
      // VP8L lossless.
      return parseVp8l(bytes, dataStart, chunkSize);
    }

    // Chunks are padded to even size.
    offset = dataEnd + (chunkSize & 1);
  }
  return null;
}

function parseVp8(
  bytes: Uint8Array,
  start: number,
  size: number,
): ImageDimensions | null {
  if (size < 10) {
    return null;
  }
  const frameTag = bytes[start];
  if (frameTag === undefined) {
    return null;
  }
  const keyframe = (frameTag & 1) === 0;
  if (!keyframe) {
    return null;
  }
  // start code 0x9d 0x01 0x2a, then 14-bit width/height.
  if (
    bytes[start + 3] !== 0x9d ||
    bytes[start + 4] !== 0x01 ||
    bytes[start + 5] !== 0x2a
  ) {
    return null;
  }
  if (start + 9 >= bytes.length) {
    return null;
  }
  const width = readUint16Le(bytes, start + 6) & 0x3fff;
  const height = readUint16Le(bytes, start + 8) & 0x3fff;
  return positiveDims(width, height);
}

function parseVp8l(
  bytes: Uint8Array,
  start: number,
  size: number,
): ImageDimensions | null {
  if (size < 5 || bytes[start] !== 0x2f) {
    return null;
  }
  const bits = readUint32Le(bytes, start + 1);
  const width = (bits & 0x3fff) + 1;
  const height = ((bits >> 14) & 0x3fff) + 1;
  return positiveDims(width, height);
}

function positiveDims(width: number, height: number): ImageDimensions | null {
  if (width <= 0 || height <= 0) {
    return null;
  }
  return { width, height };
}

function readUint16Be(bytes: Uint8Array, offset: number): number {
  return ((bytes[offset] ?? 0) << 8) | (bytes[offset + 1] ?? 0);
}

function readUint16Le(bytes: Uint8Array, offset: number): number {
  return (bytes[offset] ?? 0) | ((bytes[offset + 1] ?? 0) << 8);
}

function readUint24Le(bytes: Uint8Array, offset: number): number {
  return (
    (bytes[offset] ?? 0) |
    ((bytes[offset + 1] ?? 0) << 8) |
    ((bytes[offset + 2] ?? 0) << 16)
  );
}

function readUint32Be(bytes: Uint8Array, offset: number): number {
  return (
    (((bytes[offset] ?? 0) << 24) |
      ((bytes[offset + 1] ?? 0) << 16) |
      ((bytes[offset + 2] ?? 0) << 8) |
      (bytes[offset + 3] ?? 0)) >>>
    0
  );
}

function readUint32Le(bytes: Uint8Array, offset: number): number {
  return (
    ((bytes[offset] ?? 0) |
      ((bytes[offset + 1] ?? 0) << 8) |
      ((bytes[offset + 2] ?? 0) << 16) |
      ((bytes[offset + 3] ?? 0) << 24)) >>>
    0
  );
}
