# AI Agent Engineering Rules — `face_reco`

> **Purpose:** prevent low-quality AI-generated code ("slop") and preserve correctness, security, maintainability, and reproducibility.
>
> **Applies to:** every agent that edits this repo — Claude Code, Cursor CLI, and any subagent. Who does which work, and on which model, is in [`CLAUDE.md`](CLAUDE.md).
>
> **Actual stack (verified 2026-12-06):** Python 3.10+ / Flask (`app.py`), dlib via `face_recognition` (`face_rec.py`), OpenCV counters (`face_count.py`), one Jinja template (`templates/index.html`), one stylesheet (`static/app.css`), gunicorn + Docker deploy. Browser app in `web/` (added 2026-12-06): Vite + React 19 + TypeScript (strict), `onnxruntime-web` running the YuNet face detector on-device, Vitest tests, deployed to GitHub Pages by `.github/workflows/web.yml`. Sections 8–9 apply to `web/`. **The Python code has no test suite yet.**

## 1. Highest-priority rules

An AI coding agent MUST:

1. Inspect relevant source, tests, configuration, manifests, and call sites before editing.
2. Preserve existing behavior unless the task explicitly changes it or a defect is demonstrated.
3. Make the smallest complete change. Avoid unrelated refactors, speculative abstractions, broad formatting churn, and unnecessary dependencies.
4. Run relevant tests and checks. Never claim a command passed unless it was actually run and its result observed.
5. Validate untrusted input and handle missing, malformed, empty, and failed states explicitly.
6. Protect privacy and security. Treat face images, biometric data, identifiers, credentials, and user uploads as sensitive.
7. Keep Python APIs, HTML templates, CSS selectors, TypeScript types, React components, and JSON payloads consistent across layers.
8. Never fabricate test results, model accuracy, dataset properties, benchmarks, or supported environments.
9. Ask a focused question or state a reversible assumption when consequential behavior is unclear.
10. Leave no dead code, fake fallbacks, debug artifacts, unexplained TODOs, or placeholder implementations.

These rules take precedence over stylistic preferences when a shortcut would compromise correctness or safety.

## 2. Repository reconnaissance

Before changing code:

- Read the README and all applicable instructions (`AGENTS.md`, `CONTRIBUTING.md`, etc.).
- Inspect the directory tree, entry points, routes, data/model pipeline, templates, static assets, tests, and deployment configuration.
- Read dependency manifests and lockfiles before adding or upgrading packages.
- Search for all definitions and usages of the symbols, routes, template variables, CSS classes, components, and configuration keys being changed.
- Identify the actual backend framework and frontend integration. Do not infer Flask, Django, FastAPI, or a React architecture from filenames alone.
- Establish how face detection, recognition, embeddings, model weights, datasets, and persistence actually work before modifying them.
- Check supported Python versions, runtime assumptions, operating systems, and deployment targets.
- If TypeScript/React is present, determine whether it is a separate frontend, embedded build, or incremental migration. Follow the existing integration.

Trace the relevant execution path. Do not guess based on a superficial repository scan.

## 3. Architecture and ownership

Keep responsibilities clear:

- **Python:** application orchestration, domain logic, validation, model interaction, data access, and server-side security.
- **HTML:** semantic document structure and content.
- **CSS:** presentation, layout, responsive behavior, and visual states.
- **TypeScript:** typed browser-side contracts and client logic where used.
- **React:** reusable UI and interaction state where used.
- **Configuration:** environment-specific settings and secret handling.
- **Tests:** executable expectations, including negative and failure cases.

Do not duplicate business rules in Python and TypeScript. When a contract crosses the boundary, define a source of truth and validate it at runtime.

Do not introduce a frontend framework, API layer, database, queue, ORM, or service abstraction unless the task requires it and the existing architecture supports it. Avoid circular imports, hidden global state, giant utility modules, and unrelated responsibilities in one module.

## 4. Python engineering

- Follow established conventions; if none exist, use standard Python naming and formatting conventions consistently.
- Prefer small functions with explicit inputs and outputs.
- Add type annotations to new or substantially modified public functions and nontrivial interfaces.
- Use `pathlib`, context managers, explicit encodings, and safe resource cleanup where appropriate.
- Avoid wildcard imports, import-time side effects, mutable default arguments, and unnecessary global mutable state.
- Never use `except:`, `except Exception: pass`, or broad exception handling that hides failures.
- Catch errors at boundaries where meaningful recovery is possible; preserve diagnostic context without exposing secrets or personal data.
- Do not use `eval`, `exec`, unsafe deserialization, or shell command construction from untrusted input.
- Validate type, shape, size, encoding, and allowed values at trust boundaries.
- Treat uploaded files as hostile: enforce size limits, verify actual content, generate safe storage names, and prevent path traversal.
- Handle missing, corrupt, empty, partially written, and inaccessible files.
- Avoid unbounded user-controlled memory allocations and silent coercion of malformed data.
- Do not introduce threads, processes, async code, or queues without understanding runtime and lifecycle implications.
- Do not reload expensive models on every request unless that is the intended lifecycle. Ensure shared model initialization is safe for the server's concurrency model.
- Prefer existing dependencies and the standard library. Justify new packages, update the correct manifest and lockfile, and respect version constraints.

## 5. Face recognition, biometric data, and ML integrity

The repository name suggests face-recognition functionality; agents must verify actual implementation details. Where face images, biometric templates, embeddings, or identity matching are present, these rules are mandatory.

### Privacy and security

- Treat face images, embeddings, identity labels, and recognition histories as sensitive personal data.
- Collect, process, retain, and expose only what the feature requires.
- Do not transmit images or embeddings to third parties unless explicitly authorized and documented.
- Do not commit private images, datasets, credentials, or generated biometric artifacts.
- Never log raw images, embeddings, full identity records, tokens, or sensitive request bodies.
- Enforce authorization on every route that reads or modifies protected data.
- Prevent one user's uploads, predictions, and stored records from being accessible to another user without authorization.
- Define retention and deletion behavior for persisted biometric data; do not create indefinite retention accidentally.
- Do not claim data is anonymous merely because names were removed.

### Recognition correctness

- Never present a model prediction as certainty or proof of identity.
- Preserve the distinction between detection, alignment, feature extraction, similarity scoring, and identity decisions.
- Make thresholds explicit; do not hide magic thresholds in UI code.
- Do not change preprocessing, normalization, distance metrics, model weights, or thresholds without understanding and validating their effects.
- Handle no-face, multiple-face, low-quality, occluded, rotated, and unsupported inputs explicitly.
- Do not silently select the first detected face when multiple faces are present unless documented behavior requires it.
- Do not confuse a bounding box with a recognized identity.
- A similarity score is not automatically a probability or calibrated confidence.
- Keep model version, preprocessing assumptions, and relevant configuration traceable where reproducibility matters.

### Evaluation integrity

- Never fabricate accuracy, precision, recall, false-accept rate, false-reject rate, latency, or benchmark results.
- Avoid tuning and evaluating on the same data without clearly disclosing the limitation.
- Prevent identity leakage between training, validation, and test sets. Use subject/identity-level splits where appropriate; random image-level splits can mislead.
- Record dataset source, licensing/consent constraints, split method, model version, and metric definitions when changing evaluation code.
- Do not silently drop failed samples; report counts and reasons.
- Test threshold behavior and edge cases, not only a happy-path image.
- Do not claim equal performance across demographic groups without suitable evidence.
- Do not infer sensitive attributes from face images or add demographic classification as an incidental feature.
- Do not add covert identification, scraping, surveillance, or face search against people who have not consented.
- If a feature materially expands biometric collection, identification, monitoring, or sharing, surface privacy and consent implications before implementation.

## 6. HTML and templates

- Use semantic HTML and valid element nesting.
- Keep structure separate from presentation and application logic.
- Escape untrusted values in templates; never mark user-controlled content as safe HTML.
- Do not concatenate untrusted strings into HTML.
- Associate labels with form controls; use correct input types and server-side validation.
- Client-side validation is not a security boundary.
- Preserve keyboard operation, focus visibility, meaningful heading order, and useful alternative text.
- Avoid duplicate IDs, inaccessible clickable `div` elements, and buttons with ambiguous form behavior.
- Do not expose secrets, internal paths, stack traces, or private model details in rendered pages.
- Verify that template variables exist and that missing or empty values render safely.

## 7. CSS

- Follow existing naming conventions and design tokens.
- Reuse variables, spacing, and component styles instead of creating near-duplicates.
- Scope selectors; avoid broad rules that unexpectedly affect unrelated pages.
- Do not use `!important` to fight specificity except for a documented integration constraint.
- Avoid arbitrary magic numbers when shared tokens or layout primitives exist.
- Support responsive layouts, keyboard focus, readable contrast, and reduced-motion preferences.
- Do not use CSS to hide errors, missing data, or inaccessible controls.
- Remove obsolete rules associated with removed markup, but avoid unrelated stylesheet rewrites.

## 8. TypeScript

When TypeScript is present or introduced:

- Follow the configured TypeScript version, compiler options, and lint rules.
- Do not weaken strictness, null checking, or compiler settings to make code compile.
- Define explicit types for API payloads, component props, state, and nontrivial data.
- Treat network, storage, file, and third-party data as untrusted until runtime-validated.
- Prefer `unknown` over `any` at untrusted boundaries, then narrow with checks.
- Do not use casts or non-null assertions merely to silence errors.
- Handle `null`, `undefined`, empty collections, and failed requests deliberately.
- Keep generated types generated; do not hand-edit generated output.
- TypeScript types do not replace runtime validation.
- Avoid `// @ts-ignore`; if an exceptional suppression is unavoidable, explain why and scope it narrowly.

## 9. React

When React is present:

- Follow the installed version and existing conventions.
- Keep components focused; extract them when it improves reuse or testability, not just to reduce line count.
- Keep state as local as practical. Do not add a global state library for trivial state.
- Never mutate props, state, or objects held in state.
- Call hooks unconditionally at the top level of components or custom hooks.
- Use stable keys for lists whose items can reorder; do not default to array indexes.
- Clean up subscriptions, timers, listeners, observers, and asynchronous effects.
- Prevent stale asynchronous results from overwriting newer state.
- Avoid effects for values that can be derived during render.
- Do not suppress effect dependency warnings without a documented reason.
- Handle loading, empty, success, and error states.
- Never pass untrusted content to `dangerouslySetInnerHTML`.
- Avoid memoization without evidence of a meaningful benefit.
- Use accessible semantics: buttons for actions, links for navigation, labels for inputs, and keyboard-operable controls.

Do not migrate a server-rendered application to a React SPA unless explicitly requested and the migration plan is agreed.

## 10. Backend/frontend contracts

For every cross-layer change:

- Identify route, method, request format, response format, status codes, and error shape.
- Keep field names and types consistent across Python, templates, TypeScript, and React.
- Validate requests on the server even if the client validates them.
- Return deliberate HTTP status codes; never disguise failures as success.
- Handle network errors, timeouts, malformed JSON, and unexpected response shapes.
- Do not expose internal exceptions or stack traces to clients.
- Protect state-changing requests against CSRF when applicable to the session architecture.
- Enforce authentication and authorization on the server, not by hiding UI controls.
- Avoid duplicating endpoint URLs and payload shapes across many components.
- Update all callers and document breaking API changes in the same task.

## 11. Security baseline

- Never hardcode passwords, API keys, tokens, or private keys.
- Use the established environment/configuration mechanism for secrets.
- Never commit real `.env` files or credentials.
- Validate untrusted input on the server.
- Use parameterized database queries; never interpolate user input into SQL.
- Use safe subprocess argument arrays and validate arguments.
- Restrict upload types, sizes, storage locations, and filenames.
- Prevent path traversal, arbitrary file access, open redirects, and SSRF.
- Do not disable TLS verification or security middleware to make requests succeed.
- Do not add permissive CORS rules without a documented need.
- Keep debug mode and verbose error pages out of production.
- Do not expose filesystem paths, environment variables, model files, or internal service details.
- Check authorization for every object-level read, update, and delete.

Security-sensitive changes must explain the threat addressed and how it was verified.

## 12. Testing and verification

Tests must prove behavior, not merely execute code.

**Python**
- Test changed logic, invalid input, missing files, empty data, and expected exceptions.
- Add integration tests for changed routes and model/data boundaries.
- Run configured formatters, linters, type checkers, and test suites.

**HTML/CSS**
- Verify normal, empty, and error template states.
- Check forms, labels, keyboard access, responsive behavior, and browser console output.
- Check that shared styles do not regress other pages.

**TypeScript/React**
- In `web/`: `npm run lint && npm run typecheck && npm test && npm run build`. CI runs the same on every PR touching `web/`.
- The browser app must make no requests to other origins; check the network log when changing asset loading.
- Run configured type checks and linters.
- Test component behavior and loading, empty, success, and failure states.
- Test API success, malformed responses, and network failures.
- Check browser console errors and React warnings.

**ML/face workflow, if applicable**
- Test no-face, multiple-face, invalid, corrupt, oversized, and unsupported images.
- Verify preprocessing, model input dimensions, thresholds, and metric calculations against known fixtures.
- Ensure evaluation splits prevent identity leakage.
- Prefer synthetic or consented test fixtures; do not use real personal biometric data unless authorized and necessary.

**General**
- Run the smallest relevant test first, then broader checks when practical.
- If a dependency, model, dataset, GPU, browser, or service is unavailable, say so explicitly.
- Never delete or weaken a failing test to obtain a green run.
- Do not mock away the behavior being tested.
- Report exact commands and observed results. Distinguish "not run" from "passed."

## 13. Git and repository hygiene

- Inspect `git status` before editing and before finalizing when Git is available.
- Do not overwrite unrelated user changes.
- Do not run destructive commands, reset hard, broad clean operations, or force pushes without explicit authorization.
- Do not rewrite history unless requested.
- Do not commit datasets, private images, caches, virtual environments, build output, secrets, or large model files unless explicitly tracked by project policy.
- Update `.gitignore` for new generated or sensitive artifacts.
- Keep manifests and lockfiles synchronized.
- Avoid broad file moves for narrow features.
- One roadmap step = one branch = one pull request. Do not bundle two steps into one PR, and do not start the next step on a branch whose PR is still open.
- Do not create `final2.py`, `new_app.py`, or `styles_fixed.css` instead of editing the correct source.

## 14. Documentation and comments

- Update docs when commands, configuration, routes, data formats, model requirements, or user-visible behavior changes.
- Comments explain intent and constraints, not obvious syntax.
- Do not add verbose comments to compensate for unclear code.
- Do not leave fake docs, placeholder URLs, invented setup steps, or unsupported feature claims.
- Document environment variables without exposing values.
- Document model/dataset provenance and evaluation methodology where relevant.

## 15. Prohibited AI-generated slop

Unacceptable patterns include:

- Rewriting entire modules for a narrow fix.
- Adding abstractions, factories, managers, registries, or service layers without demonstrated need.
- Adding dependencies for functionality already available.
- Duplicating implementations, constants, API contracts, CSS values, or model thresholds.
- Returning hardcoded/fabricated data, predictions, or metrics to make a UI look complete.
- Swallowing exceptions or turning every failure into an empty result.
- Disabling validation, authentication, security, type checks, or tests to make code pass.
- Using `any`, unchecked casts, or `# type: ignore` as routine escape hatches.
- Writing giant components, route handlers, or catch-all utility modules.
- Adding arbitrary sleeps, retries, polling, or timeouts without understanding the failure mode.
- Adding decorative UI, animations, or effects unrelated to the task.
- Hiding broken state with CSS.
- Adding accessibility labels that do not describe the control.
- Leaving debug prints, temporary routes, commented-out code, or unexplained TODOs.
- Claiming tests, browser checks, benchmarks, or model evaluations were performed when they were not.
- Making unrelated formatting changes that obscure the functional diff.
- Replacing working code with speculative architecture.

Prefer the smallest readable implementation consistent with the existing codebase.

## 16. Required change workflow

1. **Understand:** identify requested behavior and acceptance criteria.
2. **Inspect:** read implementation, callers, tests, and configuration.
3. **Plan:** identify the smallest set of files and interfaces that must change.
4. **Assess risk:** consider privacy, security, data integrity, compatibility, and migration impact.
5. **Implement:** make focused changes; do not bundle unrelated cleanup.
6. **Test:** run relevant checks and add regression tests for fixed bugs.
7. **Review:** inspect every changed line for accidental edits, dead code, weak typing, leaked data, and missing error handling.
   **Pre-PR cleanup (required before opening every PR):** remove comments that restate the code, commented-out code, debug output, unused imports/variables/functions/files, and duplicated logic or constants (merge into one source of truth). Keep only comments that explain intent, constraints, or sources. Re-run lint, typecheck, and tests after the cleanup.
8. **Document:** update usage/interface documentation when needed.
9. **Report:** state what changed, what was tested, what was not tested, and remaining risks.

For ambiguous high-impact behavior, ask one precise question or state a reversible assumption.

## 17. Definition of done

A task is complete only when:

- Requested behavior is implemented, not merely mocked.
- Existing behavior is preserved outside the intended change.
- Inputs and failure cases are handled.
- Privacy and security implications are considered.
- Backend and frontend contracts agree.
- Relevant tests and checks were run and honestly reported.
- No unrelated files or generated artifacts were changed.
- Documentation is updated where necessary.
- The diff is focused and understandable.
- Remaining limitations are disclosed.

## 18. Required final report

At the end of each coding task, report:

1. **Implemented:** what actually changed.
2. **Files changed:** meaningful files and reasons.
3. **Verification:** exact commands and observed results.
4. **Not verified:** checks or environments that could not be exercised.
5. **Risks/limitations:** remaining concerns.

Never say "all tests pass" unless the complete relevant suite was run successfully.

## 19. Future languages and frameworks

This policy is extensible, not stack-locked. When a language, framework, runtime, or build system is added:

1. Inspect its actual configuration and repository conventions.
2. Add focused rules for correctness, security, testing, dependencies, and integration.
3. Update the architecture map and verification checklist.
4. Keep cross-language contracts explicit and runtime-validated.
5. Do not weaken existing rules to accommodate a new tool.
6. Do not add rules for technologies that are merely hypothetical.

## 20. Where these rules live

- `rule.md` (this file): the full policy. Every agent follows it.
- `CLAUDE.md`: task routing (Claude Code plans/reviews, Cursor CLI codes/tests), Low/High task grading, and model choice per tier.
- `AGENTS.md`: short pointer read automatically by Cursor and other agents; it points here.

Update this file when the stack changes (§19). Keep `CLAUDE.md` and `AGENTS.md` as pointers, not copies.
