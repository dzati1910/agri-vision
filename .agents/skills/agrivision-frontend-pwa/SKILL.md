---
name: agrivision-frontend-pwa
description: >-
  Use when building, updating, or testing the AgriVision mobile PWA, Preact/Vite
  TypeScript UI, camera capture/canvas prep, IndexedDB offline sync queue, row
  heatmap views, or Caddy HTTPS deployment config.
---

# AgriVision Mobile Field PWA Workflow

## Core Responsibilities
1. **Contract-First Types & Track Boundary:**
   - Never hand-write API TypeScript DTOs. Generate types strictly via `npm run gen:types` from `api/openapi-v1.yaml` and run the Vite mock server (`VITE_USE_MOCK=true npm run dev`) when backend PRs are in flight.
   - Keep all source edits inside `frontend/` and `deploy/` (`src/web/dist/` is strictly compiled build output). Never edit Python files under `src/` or `Makefile` directly; coordinate backend changes through `api/openapi-v1.yaml` and Track 1.
2. **Adaptive Field Media Pipeline (`<= 16 MP` vs `> 16 MP`):**
   - Capture via `<input type="file" accept="image/*" capture="environment">`.
   - Decode via `createImageBitmap(file)` inside `try/finally`, calling `bitmap.close()` immediately after `<canvas>` draw and revoking ObjectURLs to prevent ~200 MB mobile RAM spikes.
   - If `width * height > 16_000_000` (e.g., Galaxy S25 50MP): extract a native-resolution center crop (`<= 1280x1280`, JPEG `0.90`, zero downscale), send `is_full_image=false` to `POST /api/v1/inspections/triage`, display a subtle center aiming reticle + POP 03 tips (4:3 native, Scene Optimizer OFF, 3x lens), and upload the raw file via `PUT /api/v1/inspections/{id}/full-image`.
   - If `width * height <= 16_000_000` (e.g., 8–12MP field phones): keep the full leaf frame (JPEG `0.92`, zero downscale) and send once with `is_full_image=true` so edge pests are preserved without a second `PUT /full-image` upload.
3. **Offline Resilience (`idb` + Workbox):**
   - Queue ONLY network failures, timeouts, and transient `502`/`503`/`504` responses in `IndexedDB`. NEVER queue HTTP `400`, `401`, `403`, `413`, or `422` (`low_resolution` / `blurry_image` / `invalid_image`): on `422`, show Portuguese retake guidance; on `401`/`403`, clear saved PIN and re-prompt; on `400`/`413`, display actionable error feedback.
   - Guard queue flushes with `navigator.locks` and catch `QuotaExceededError`. Only transition `pending_triage -> pending_full_image` (dropping `triageBlob`) for `is_full_image === false` (`> 16 MP`) once `inspection_id` returns; `is_full_image === true` completes in one step.
   - Configure `vite-plugin-pwa` (Workbox) with `NetworkOnly` for `/api/v1/*` and `?pin=` routes; emit production static files into `src/web/dist/` (no Node runtime in production).
4. **Access Control & Human-First UI:**
   - Parse `?pin=` links on startup, persist in `localStorage`, and strip `?pin=` via `history.replaceState`. Send `X-Access-Pin` (when present; omit when `role === "open"` without PIN) on every `fetch()`, including `.xlsx`, `.zip`, and `/api/v1/inspections/{id}/image` Blob/ObjectURL loads (never raw `<a href download>` or `<img src="/api/v1/...">`; revoke image ObjectURLs on drawer close).
   - Treat `role === "open"` identically to `"team"`; in `"analyst"` mode, hide capture, treatment logging, area creation, and `.zip` dataset export.
   - Organize field capture and heatmaps around `Área -> Fila -> Ponto`, render absent `SPAD-502` as `"N/D"`, identify classes by semantic `PestClass` names (never hardcoded integer IDs), surface `model_mode !== "real_5class"` banners clearly, and never display low-level blur/resolution metrics in analytics tables or exports.

## Verification Checklist
- Run `cd frontend && npm run gen:types && npm test && npm run typecheck && npm run build` and verify clean output in `src/web/dist/`.
- Run Playwright mobile viewport (`390x844`) tests covering `<=16MP` vs `>16MP` upload branching, offline/online queue sync, `422` non-queueing rejection UX, `analyst` vs `open`/`team` isolation, authenticated Blob downloads, `model_mode` banner, and zero horizontal overflow.
