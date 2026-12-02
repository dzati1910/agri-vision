# AgriVision Workspace Guardrails

## Scientific & Domain Invariants (IFSertãoPE SUAP 3268/2026)
- **Target & Layout:** *Planococcus citri* on grapevine (BRS Vitória / Itália). V1 field operations organize vines as `Área -> Fila (horizontal) -> Ponto/Planta`; `SPAD-502` is optional (`NULL` / `N/D` when absent, never `0.0` or `48.0`).
- **5-Class Semantic Normalization (CRITICAL):** Legacy synthetic weights (`output/models/yolov8_pest_best.*`) used `0=nymph, 1=adult, 2=ovisac`, whereas the official IFSertãoPE POP 04 CVAT protocol uses `0=Pcitri_adulto, 1=Pcitri_ninfa, 2=Pcitri_colonia, 3=sintoma_fumagina, 4=sintoma_clorose`. Above `src/models/`, ALWAYS map and persist by canonical semantic name (`PestClass`), never hardcode integer class IDs across API, DB, MIP rules, or UI.
- **Model Honesty:** Always expose `model_mode` (`real_5class`, `synthetic_3class`, `reference_fallback`). Never present synthetic or morphological fallback predictions as field-validated intelligence.
- **Anti-Data-Leakage:** Dataset splits for training/validation/blind test MUST group strictly by biological `plant_id` (`GroupKFold`, never random image splits).

## Engineering & Human-Readability Rules
- **Contract-First (2 Devs):** Treat `api/openapi-v1.yaml` as the single source of truth between Track 1 (Backend/AI) and Track 2 (Frontend/PWA). Never rename API fields without updating the OpenAPI contract first.
- **Human-First Outputs:** Keep `README.md` concise like a project card, and keep Excel `.xlsx` reports purely agronomic/readable (never add technical camera columns like `blur_score`, `width`, `height` to DB/spreadsheets).
- **No Concurrent Excel Writes:** Never append to a shared `.xlsx` file on disk per upload; always store ground truth in SQLite/PostgreSQL and stream `.xlsx` dynamically on read.
- **Runtime Type Hints (`src/`):** Every module under `src/` must resolve `typing.get_type_hints()` at runtime (verified by `tests/test_entities_and_metrics.py`); never guard annotated types behind `if TYPE_CHECKING:`.
- **Git Workflow:** Never push directly to `main` or backdate commits; use short feature branches and PRs with Conventional Commits (`feat:`, `fix:`, `docs:`, `chore:`, `ci:`, `test:`).
- **Language Convention (PT-BR / Technical EN):** From V1 onward, write commit descriptions, code comments, docstrings, and user-facing strings in Portuguese (BR), while keeping code identifiers (`VineRow`, `area_id`) and OpenAPI schema keys in English. Legacy English comments/docstrings are left untouched in feature PRs and scheduled for one dedicated translation-only PR.
