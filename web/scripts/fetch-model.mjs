// Downloads the face embedder from the v1.0 release into public/models/ (if it is not
// already there) and checks its SHA-256, so the repo does not carry the 24 MB file.
// The site still serves the model from its own origin.
import { createHash } from 'node:crypto';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const FILE = 'face_embedding_r18_hsface20k_distill_int8.onnx';
const URL = `https://github.com/CHAOLIN99/face_reco/releases/download/v1.0/${FILE}`;
const SHA256 = '223b1128b83d62141bdd76cd32599d9b4d5357811ed95add24a8ed904cbc6b8c';

const dest = join(dirname(fileURLToPath(import.meta.url)), '..', 'public', 'models', FILE);
const sha = (buf) => createHash('sha256').update(buf).digest('hex');

if (existsSync(dest) && sha(readFileSync(dest)) === SHA256) process.exit(0);

const res = await fetch(URL);
if (!res.ok) throw new Error(`Download failed: ${res.status} ${URL}`);
const buf = Buffer.from(await res.arrayBuffer());
if (sha(buf) !== SHA256) throw new Error(`SHA-256 mismatch for ${FILE}: got ${sha(buf)}`);
writeFileSync(dest, buf);
console.log(`Fetched ${FILE} (${buf.length} bytes)`);
