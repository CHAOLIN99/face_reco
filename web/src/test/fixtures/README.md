# Synthetic face fixtures

Cut from Vec2Face-generated imagery — **not photographs of real people**.

- **Source image:** `asset/random-id.png` from Hugging Face model repo
  [`BooBooWu/Vec2Face`](https://huggingface.co/BooBooWu/Vec2Face)
- **Upstream project:** [HaiyuWu/Vec2Face](https://github.com/HaiyuWu/Vec2Face)
- **License:** MIT
- **Copyright:** Copyright (c) 2024 Haiyu Wu

| File | Contents |
|------|----------|
| `synthetic_one_face.jpg` | Scene crop with exactly one face (YuNet score ≥ 0.9) |
| `synthetic_three_faces.jpg` | Scene crop with exactly three faces (YuNet score ≥ 0.9) |
| `aligned_identity_a.jpg` | ArcFace-aligned 112×112 crop (identity A) |
| `aligned_identity_b.jpg` | ArcFace-aligned 112×112 crop (identity B) |

Regenerate via `python tools/export_embedder.py --write-fixtures` (see `tools/README.md`).
