---
name: agrivision-backend-ai
description: >-
  Use when implementing, debugging, or reviewing AgriVision Python backend,
  FastAPI endpoints, SQLAlchemy storage, SAHI/YOLO/ONNX inference, Excel/dataset
  exports, or IFSertãoPE research training and biostatistics pipelines.
---

# AgriVision Backend & AI Workflow

## Core Responsibilities
1. **Contract & Spec Alignment:** Before changing `src/`, check `api/openapi-v1.yaml` and `docs/superpowers/specs/2026-12-01-agrivision-v1-design.md`. Read [pop-ifsertaope.md](./references/pop-ifsertaope.md) whenever touching dataset parsers, CVAT exports, training scripts, or SPAD/biostatistics workflows.
2. **Runtime Type-Hint Invariant:** Every type used in annotations inside `src/` MUST be imported and resolvable at runtime (never gate annotated types behind `if TYPE_CHECKING:`). Verify with `.venv/bin/pytest tests/test_entities_and_metrics.py -v`.
3. **5-Class, Model Honesty & EXIF Normalization:**
   - Always normalize EXIF orientation (`PIL.ImageOps.exif_transpose` / `cv2.imdecode`) before running `OpticalQualityGate`, SAHI inference, or persisting `full_image_path`.
   - Route macro symptoms (`symptom_sooty_mold`, `symptom_chlorosis`) through `evaluate_full_image=True` (`full_image_only_classes`) while keeping millimeter pests (`nymph`, `adult`, `ovisac`) on 640x640 SAHI tiles + BABF.
   - Canonical `PestClass` <-> POP 04 mapping: `planococcus_citri_adult`=`Pcitri_adulto`, `planococcus_citri_nymph`=`Pcitri_ninfa`, `planococcus_citri_ovisac`=`Pcitri_colonia`, `symptom_sooty_mold`=`sintoma_fumagina`, `symptom_chlorosis`=`sintoma_clorose`. Translate integer IDs at `ModelRegistry` so POP 04 (`0=adulto`) and legacy synthetic (`0=nymph`) never collide above `src/models/`. Export YOLO `.zip` datasets strictly in POP 04 order (`0..4`).
   - Always propagate `model_mode` (`real_5class`, `synthetic_3class`, `reference_fallback`) to API, DB, and Excel. Never initialize 5-class POP 04 fine-tuning from legacy 3-class `yolov8_pest_best.*` weights without explicit class-head reinitialization.
4. **Two-Speed API & Spreadsheet Safety:**
   - Reject unreadable, `<1280px`, or blurry uploads at `OpticalQualityGate` with HTTP `422 {"detail": {"code", "message"}}` before touching DB rows.
   - Adaptive triage intake: when `is_full_image=true` (`<=16MP`), store the EXIF-normalized image directly in `storage/raw/` with `status="queued"` and triage a center crop in RAM; when `is_full_image=false` (`>16MP`), store the center crop in `storage/triage/` with `status="triaged"` awaiting `PUT /api/v1/inspections/{id}/full-image`.
   - Keep DB schemas and `.xlsx` workbooks purely agronomic/readable; never persist or export ANY camera/intake metrics (`blur_score`, `laplacian_var`, `width`, `image_width`, `height`, `camera_model`, etc.). Never write shared `.xlsx` files to disk—stream 3-sheet workbooks via `BytesIO` (`openpyxl`) and compute Option A row priorities from distinct `plant_spot` latest consolidated states post-treatment.
5. **Research Pipeline Discipline (SUAP 3268/2026):**
   - Preserve `P[Planta]_D[Dia]_T[Tratamento]_[MODALIDADE]_[Seq].jpg` parsing/auditability for lab data; for field captures (`Área -> Fila -> Ponto`), derive canonical `plant_id = f"{area_id}:{row_id}:{plant_spot}"` so `PlantIDGroupSplitter` (`GroupKFold` 70% train / 15% val / 15% blind test by `plant_id`) never falls back to per-image IDs or mixes plants across splits.
   - Treat `spad_reading` as `Optional[float] = None` (never substitute `0.0` or `48.0`; render `N/D` when absent, skip `None` in correlation, and return `None` stats when `< 2` valid samples).

## Verification Checklist
- Run `.venv/bin/pytest -v` (confirm `test_runtime_type_hints_all_modules`, `test_openapi_contract.py`, and `test_streamlit_app_caching_and_sample_switching` pass).
- Verify any API schema edit updates `api/openapi-v1.yaml` in the same PR.
