# CLAUDE.md — face_reco (Face Studio)

Read this first, then follow [`rule.md`](rule.md) for every code change.
`rule.md` covers *what good code looks like here*; this file covers *who does the work and on which model*.
If the two ever conflict, `rule.md`'s safety and correctness rules win.

## Project at a glance

- Flask web UI + JSON API (`app.py`), dlib/`face_recognition` recognizer (`face_rec.py`), face/person counters (`face_count.py`), Jinja template `templates/index.html`, CSS `static/app.css`.
- Python 3.10+, deps in `requirements.txt`; deployed via `Dockerfile` / `Procfile` (gunicorn, 1 worker, 2 threads); `docker-publish.yml` builds the Docker image.
- Public browser app in `web/` (React + TypeScript, on-device ONNX models), deployed to https://chaolin99.github.io/face_reco/ by `web.yml` on pushes to `main`. Checks: `npm run lint && npm run typecheck && npm test && npm run build` in `web/`.
- **The Python code has no test suite yet.** Do not say "tests pass": say what was actually run.
- Face photos and datasets are not in the repo (`data/known_faces/` holds only a README). Keep it that way.

## 1. Division of labour

| Who | Does | Never does |
|-----|------|-----------|
| **Claude Code** (this session) | Understand the request, plan, split into tasks, grade each task Low/High, write the brief for Cursor, review the diff, verify, report | Write production code or tests itself when Cursor is available |
| **Cursor CLI** (`cursor-agent`) | Write and edit code, write tests, run tests, linters and scripts, fix what its own run turned up | Decide scope, change thresholds or privacy behavior on its own, commit, push |

Why: Claude tokens go to the judgement work (planning, review). Bulk typing and test loops go to Cursor.

This overrides the global OMC rule "route code to `executor`". In this repo, coding goes to Cursor CLI.
Use the OMC `executor` only if Cursor is unavailable (see §6).

## 2. Grade every task: Low or High

Grade each task *before* assigning it. When in doubt, grade High.

**Low**: mechanical, local, easy to check:
- Typos, copy, comments, docs, README sections
- Renaming within one file; small CSS or template tweaks with no logic
- Adding a test for behavior that already exists and is clearly specified
- Running tests, linters or scripts and summarizing the output
- Codebase lookups ("where is X used?")

**High**: any one of these makes it High:
- Touches more than one module, or a backend↔frontend contract (route, JSON shape, template variable)
- Touches face detection, recognition, embeddings, thresholds, preprocessing, distance metrics or evaluation (`face_rec.py`, `face_count.py`, the evaluate route)
- Touches uploads, file paths, auth, secrets, logging of user data, or anything else in `rule.md` §5 or §11
- Concurrency or model lifecycle (gunicorn threads, shared model state, caching)
- Debugging a failure whose cause is not yet known
- A Low task that has already failed once

## 3. Model per tier

### Claude Code side (planning, review, verification)

| Tier | Model | Use for |
|------|-------|---------|
| Low | **`haiku`** (below Sonnet) | Lookups, file search (`Explore`/`explore` agent), summarizing Cursor output, doc-only review, writer tasks |
| High (default) | **`sonnet`** | Planning normal features, code review, verification of a Cursor diff |
| High (hard) | **`opus`** | Architecture, security/privacy review, ML correctness (thresholds, metrics, leakage), root-cause debugging, or when Sonnet's first attempt was wrong |

Pick the cheapest model that can actually solve the problem. Start High tasks on `sonnet` and escalate to `opus` only for the cases in the table, or after Sonnet fails. Never use `opus` for a Low task.
Delegate with `Agent(..., model="haiku" | "sonnet" | "opus")`. The main session model only orchestrates: it should not do Low work itself if a Haiku agent can.

### Cursor CLI side (coding, testing)

Model IDs checked with `cursor-agent --list-models` on 2026-12-06. Re-check if a call fails with an unknown model.

| Tier | Primary model | Alternative |
|------|---------------|-------------|
| Low | `composer-2.5-fast` | `gpt-5.3-codex-low` |
| High | `claude-sonnet-5-thinking-high` | `gpt-5.3-codex-high` |
| High, after a failed attempt | `claude-opus-5-5-high` | `gpt-5.3-codex-xhigh` |

Choose the tier's model on purpose; don't default to `auto`.
Exception: if Cursor answers "out of usage" for the named model (this happened on 2026-12-06), retry once with `--model auto` and say so in the final report. For a High task on `auto`, the Claude-side review (§5) must be done by `opus`.

## 4. How to call Cursor

Run from the repo root (this worktree), non-interactive:

```bash
cursor-agent -p --trust --force --output-format text \
  --model composer-2.5-fast \
  "$(cat /path/to/brief.md)"
```

- `-p` prints and exits; `--trust` skips the workspace prompt; `--force` lets it run the test commands.
- Write the brief to a scratch file and pass it in. Do not paste file contents into the brief: give paths and line ranges, and Cursor reads them itself.
- Run long jobs with `run_in_background` and wait for the notification. Do not poll.
- One brief = one task = one tier. Split mixed work into separate calls.

### Brief template (keep it short)

```markdown
Task: <one sentence>
Tier: Low | High
Rules: follow rule.md in the repo root (sections <n, m> apply most).
Files: <paths and line ranges to read / change>
Do: <exact acceptance criteria>
Don't: change files outside the list; change thresholds, preprocessing or privacy behavior unless stated; add dependencies; git commit/push/reset/clean.
Verify: run <exact command(s)> and report the real output.
Reply with ONLY: files changed (one line each), commands run + pass/fail, anything you could not do. No code dumps.
```

## 5. Review loop (Claude)

1. Read Cursor's short reply.
2. Review with `git diff --stat`, then `git diff -- <file>` per file. Do not re-read whole files.
3. Check the diff against `rule.md` §15 (slop) and §17 (definition of done).
4. Re-run only the decisive check yourself (the one test or command that proves the change). Do not re-run everything Cursor already ran.
5. Problems found → send a focused fix brief to Cursor (same tier; escalate one model step on the second failure). Do not fix it yourself.
6. High tasks get the review from a separate agent (`code-reviewer` / `verifier` on `sonnet`, or `opus` for security/ML). Do not self-approve.
7. Before opening the PR, run the `rule.md` §16 pre-PR cleanup: Cursor (Low tier) removes unnecessary comments and redundant code, then re-runs the checks; Claude checks the cleanup diff.
8. Each roadmap step ships as its own branch and PR (`rule.md` §13).
9. Final report in the `rule.md` §18 format.

## 6. Token-efficiency rules

- `face_count.py` (~58 KB), `face_rec.py` (~31 KB) and `app.py` (~22 KB) are large. Find things with `grep -n`, then read ranges with `offset`/`limit`. Never read them whole without need.
- Give Cursor paths, not content. Ask Cursor for summaries, not code dumps.
- Reuse what is already known in this conversation. Don't re-explore.
- Batch independent lookups into one message; send Low lookups to a `haiku` agent.
- Keep plans and reports short: bullets, no restating the request.
- Fallback: if `cursor-agent` is missing, not logged in, or errors twice, tell the user. With their OK, use the OMC `executor` agent with the same tier mapping (`haiku` Low, `sonnet`/`opus` High).

## 7. Hard stops (ask the user first)

- Changing recognition thresholds, distance metric, preprocessing or the model
- Anything that widens biometric collection, retention or sharing (`rule.md` §5)
- New dependencies, new services, or a frontend framework
- Git commit, push, or any destructive git command
