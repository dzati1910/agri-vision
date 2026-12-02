# AgriVision V1 — Trilha 1 (Dev Backend, IA & Dados) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implementar integralmente a Trilha 1 do AgriVision V1: normalização semântica das 5 classes (compatível com POP 04 oficial e pesos legados), roteamento macro/tiles no SAHI, regras MIP com SPAD opcional, persistência SQLAlchemy WAL, normalização EXIF + Quality Gate, API FastAPI conforme `api/openapi-v1.yaml`, Worker assíncrono, Excel 3 abas e exportador de dataset POP 04.

**Architecture:** Todo o domínio, visão computacional, armazenamento e HTTP vivem em `src/`, mantendo compatibilidade com [app.py](file:///home/dzati/PycharmProjects/agri-vision-portfolio/app.py) e testes existentes. Dev 1 detém exclusividade sobre `src/`, `requirements.txt`, `pyproject.toml` e `Makefile` para evitar colisões com Dev 2 (que trabalha em `frontend/`).

**Tech Stack:** Python >=3.11, FastAPI, Uvicorn, SQLAlchemy >=2.0 (SQLite WAL), OpenCV + Pillow (`ImageOps.exif_transpose`), OpenPyXL, Pytest, HTTPX.

**Spec:** [docs/superpowers/specs/2026-12-01-agrivision-v1-design.md](file:///home/dzati/PycharmProjects/agri-vision-portfolio/docs/superpowers/specs/2026-12-01-agrivision-v1-design.md)  
**Contract:** `api/openapi-v1.yaml` (Dia 0)

## Global Constraints

- **Invariante de CI (`test_runtime_type_hints_all_modules`):** todo módulo em `src/` deve resolver `typing.get_type_hints()` em runtime; nunca usar imports só dentro de `if TYPE_CHECKING:` nas assinaturas.
- **Normalização semântica das 5 classes:** pesos sintéticos legados usam `0=nymph, 1=adult, 2=ovisac`; POP 04 oficial (CVAT) usa `0=Pcitri_adulto, 1=Pcitri_ninfa, 2=Pcitri_colonia, 3=sintoma_fumagina, 4=sintoma_clorose`. Acima de `src/models/`, tudo opera por `PestClass` semântico (`nymph`, `adult`, `ovisac`, `sooty_mold`, `chlorosis`).
- **Normalização EXIF:** decodificar e normalizar orientação antes de rodar `OpticalQualityGate`, `HyperInferencePipeline` e gravar `full_image_path` para evitar caixas giradas 90° em relação ao `<canvas>` do PWA.
- **Sem colunas técnicas no banco/Excel:** `blur_score`, `width`, `height` não entram em `inspections` nem no `.xlsx`.
- **Dono exclusivo:** `src/api/main.py` e `Makefile` pertencem a esta trilha (incluindo mount estático de `src/web/dist/` na Sprint 1).

## Review Focus

- `LeafSample` em `src/domain/entities.py` não pode quebrar ordem de campos ao tornar `spad_reading: Optional[float] = None`, e `app.py:362` (`"MODERADO"` vs `"MODERADA"`) deve ser corrigido sem quebrar `AppTest` — pinned in Task 2 & Task 4.
- `ModelRegistry` mapeia corretamente tanto pesos legados (`0=nymph, 1=adult`) quanto POP 04 (`0=adult, 1=nymph`) para `PestClass` canônicos, e exportação YOLO `.zip` sai sempre na ordem POP 04 — pinned in Task 6 & Task 11.
- `OpticalQualityGate` aplica normalização EXIF, rejeita `<1280px` ou blur `< min_blur_variance` com HTTP `422 {"detail": {"code", "message"}}` antes de tocar no banco — pinned in Task 7 & Task 9.
- `GET /api/v1/inspections/{id}/image?variant=triage|full` respeita PIN de leitura e retorna `404` se `full` ainda não foi enviado — pinned in Task 9.
- `RowAnalytics` implementa Opção A (`plant_spot` distinto mais recente no ciclo pós-tratamento + `TRATADA (Aguardando Reavaliação)` + `triaged_count`/`consolidated_count`) — pinned in Task 10.

---

### SPRINT 1 — Núcleo, Dados & API Base (Desbloqueia Checkpoint 1)

#### Task 1: Dependências, Settings e Alvos do `Makefile`

**Files:**
- Modify: `requirements.txt:1-15`
- Modify: `pyproject.toml:14-29`
- Modify: `Makefile:1-32`
- Create: `src/config/__init__.py`
- Create: `src/config/settings.py`
- Test: `tests/test_settings.py`

**Interfaces:**
- Produces: `Settings` dataclass e `get_settings() -> Settings` em `src/config/settings.py` (`env`, `database_url`, `storage_dir`, `web_dist_dir`, `model_backend`, `model_path`, `onnx_path`, `model_schema` `"auto"|"pop04"|"legacy_synthetic"`, `is_field_trained`, `embedded_worker`, `team_pin`, `analyst_pin`, `min_blur_variance`, `min_image_side_px`).

- [ ] **Step 1:** Atualizar `requirements.txt` e `pyproject.toml` adicionando `fastapi>=0.115.0`, `uvicorn[standard]>=0.30.0`, `python-multipart>=0.0.9`, `sqlalchemy>=2.0.30`, `openpyxl>=3.1.2`, `httpx>=0.27.0`, `pillow>=10.0.0`.
- [ ] **Step 2:** Atualizar `Makefile` adicionando `api` (`uvicorn src.api.main:app --host 0.0.0.0 --port 8000`) e `worker` (`python -m src.worker.consolidation_worker`), corrigindo também a menção obsoleta a `47` testes no `help`.
- [ ] **Step 3: Write failing test in `tests/test_settings.py`**

```python
import pytest
from src.config.settings import get_settings, Settings


def test_settings_env_and_production_pin_requirement(monkeypatch, tmp_path):
    monkeypatch.setenv("AGRIVISION_STORAGE_DIR", str(tmp_path))
    monkeypatch.setenv("AGRIVISION_TEAM_PIN", "4321")
    s = get_settings()
    assert isinstance(s, Settings)
    assert s.min_image_side_px == 1280
    assert s.team_pin == "4321"

    monkeypatch.setenv("AGRIVISION_ENV", "production")
    monkeypatch.delenv("AGRIVISION_TEAM_PIN", raising=False)
    with pytest.raises(ValueError, match="AGRIVISION_TEAM_PIN"):
        get_settings()
```

- [ ] **Step 4: Run test to verify it fails** -> `.venv/bin/pytest tests/test_settings.py -v` (FAIL `ModuleNotFoundError`)
- [ ] **Step 5: Implement `src/config/settings.py`** -> validar `min_blur_variance >= 0`, `min_image_side_px >= 640`, exigir `team_pin` quando `env == "production"`.
- [ ] **Step 6: Run test to verify it passes** -> `.venv/bin/pytest tests/test_settings.py -v` (PASS)
- [ ] **Step 7: Commit** -> `git commit -m "chore(config): add V1 deps, settings, and Makefile api/worker targets"`

---

#### Task 2: Normalização Semântica 5 Classes (Legado vs POP 04)

**Files:**
- Modify: `src/domain/entities.py:13-22,202-223`
- Modify: `configs/default_config.yaml:25-33`
- Modify: `src/models/yolo_detector.py:22-35`
- Modify: `src/models/onnx_detector.py:29-43`
- Modify: `src/data/yolo_parser.py:100-115`
- Modify: `src/data/coco_parser.py:23-35`
- Modify: `src/utils/visualizer.py:19-25,54-57`
- Test: `tests/test_entities_and_metrics.py`

**Interfaces:**
- Produces em `src/domain/entities.py`:
  - `PestClass` (5 membros: `NYMPH`, `ADULT`, `OVISAC`, `SOOTY_MOLD = "symptom_sooty_mold"`, `CHLOROSIS = "symptom_chlorosis"`)
  - `LEGACY_SYNTHETIC_CLASS_MAP: Dict[int, str]` (`0=nymph, 1=adult, 2=ovisac, 3=sooty_mold, 4=chlorosis`)
  - `POP04_CLASS_MAP: Dict[int, str]` (`0=adult, 1=nymph, 2=ovisac, 3=sooty_mold, 4=chlorosis`)
  - `POP04_EXPORT_NAMES: Dict[int, str]` (`{0: "Pcitri_adulto", 1: "Pcitri_ninfa", 2: "Pcitri_colonia", 3: "sintoma_fumagina", 4: "sintoma_clorose"}`)
  - `normalize_class_name(raw_name: str) -> str` (traduz `"Pcitri_adulto"`/`"adult"` -> `PestClass.ADULT.value`, etc.)
  - `SYMPTOM_CLASS_NAMES: Tuple[str, ...] = (PestClass.SOOTY_MOLD.value, PestClass.CHLOROSIS.value)`
  - `LeafSample` com `spad_reading: Optional[float] = None` **após** `image_shape` (ou com defaults seguros sem quebrar construtores posicionais existentes onde `spad_reading` é passado).

- [ ] **Step 1: Write failing test in `tests/test_entities_and_metrics.py`**

```python
def test_five_class_semantic_normalization_and_optional_spad():
    from src.domain.entities import (
        POP04_CLASS_MAP, LEGACY_SYNTHETIC_CLASS_MAP, PestClass, normalize_class_name, LeafSample
    )
    assert normalize_class_name("Pcitri_adulto") == PestClass.ADULT.value
    assert normalize_class_name("Pcitri_ninfa") == PestClass.NYMPH.value
    assert normalize_class_name("Pcitri_colonia") == PestClass.OVISAC.value
    assert normalize_class_name("sintoma_fumagina") == PestClass.SOOTY_MOLD.value
    assert normalize_class_name("sintoma_clorose") == PestClass.CHLOROSIS.value
    assert POP04_CLASS_MAP[0] == PestClass.ADULT.value
    assert LEGACY_SYNTHETIC_CLASS_MAP[0] == PestClass.NYMPH.value

    s = LeafSample(sample_id="S1", plant_id="P1", treatment="T0", spad_reading=None, image_shape=(100, 100, 3))
    assert s.spad_reading is None
```

- [ ] **Step 2: Run test to verify it fails** -> `.venv/bin/pytest tests/test_entities_and_metrics.py -v`
- [ ] **Step 3: Implement updates preserving positional `LeafSample(sample_id, plant_id, treatment, spad_reading, image_shape)`**
  *(Dica: colocar `image_shape: Tuple[int, int, int] = (0, 0, 0)` com default para manter a ordem posicional de `spad_reading: Optional[float] = None` sem quebrar nenhum teste existente!)* Atualizar `CLASS_COLORS` por `class_name` e `class_id`, mantendo compatibilidade dos testes atuais.
- [ ] **Step 4: Run tests** -> `.venv/bin/pytest tests/test_entities_and_metrics.py tests/test_parsers.py -v` (PASS)
- [ ] **Step 5: Commit** -> `git commit -m "feat(domain): add 5-class semantic normalization bridging legacy and POP04 IDs"`

---

#### Task 3: Roteamento Macro vs. Tiles no `HyperInferencePipeline`

**Files:**
- Modify: `src/pipeline/hyper_inference.py:37-110`
- Test: `tests/test_pipeline_integration.py`

**Interfaces:**
- Consumes: `SYMPTOM_CLASS_NAMES`, `normalize_class_name` (`src/domain/entities.py`).
- Produces: `HyperInferencePipeline(..., full_image_only_classes: Optional[Sequence[str]] = SYMPTOM_CLASS_NAMES)` filtrando por `normalize_class_name(det.class_name)` nos tiles sempre que `should_eval_full` for `True`.

- [ ] **Step 1: Write failing test in `tests/test_pipeline_integration.py`** -> verificar que detecções de `symptom_sooty_mold` vindas dos tiles são descartadas quando `evaluate_full_image=True`, mantendo as da passada inteira e mantendo `nymph` dos tiles (independentemente de o class_id ser POP 04 ou legado).
- [ ] **Step 2: Run test to verify failure**
- [ ] **Step 3: Implement filtering by normalized semantic class name in `src/pipeline/hyper_inference.py`**
- [ ] **Step 4: Run `tests/test_pipeline_integration.py` (PASS)**
- [ ] **Step 5: Commit** -> `git commit -m "feat(pipeline): filter macro symptom classes by semantic name on full pass"`

---

#### Task 4: Motor MIP 5 Classes, SPAD Opcional & Correção do Badge no `app.py`

**Files:**
- Modify: `src/pipeline/agronomic_analyzer.py:17-160`
- Modify: `app.py:361-368` (corrigir `"MODERADO"` -> `"MODERAD"`)
- Test: `tests/test_agronomic_analyzer.py`

**Interfaces:**
- Produces: `PestCounts` dataclass (`nymph`, `adult`, `ovisac`, `sooty_mold`, `chlorosis`, property `total_pests`) e `AgronomicPestAnalyzer.evaluate_detections(detections, spad_reading=None) -> InfestationSeverity` + compatibilidade posicional `evaluate_sample_severity(detected_pests, spad_reading=None, *, counts: Optional[PestCounts] = None)`.

- [ ] **Step 1: Write failing tests in `tests/test_agronomic_analyzer.py`** -> testar as 5 regras determinísticas (Spec 4.1), `spad_reading=None` (`chlorophyll_loss_percent is None`), `analyze_dataset_correlation` ignorando `None` e retornando correlação `None` quando `<2` válidos.
- [ ] **Step 2: Run test to verify failure**
- [ ] **Step 3: Implement updates em `agronomic_analyzer.py` e corrigir `app.py:362`**
- [ ] **Step 4: Run `.venv/bin/pytest tests/test_agronomic_analyzer.py tests/test_pipeline_integration.py -v` (PASS)**
- [ ] **Step 5: Commit** -> `git commit -m "feat(agronomy): implement 5-class MIP rules, optional SPAD, and app badge fix"`

---

#### Task 5: Schema SQLAlchemy WAL & Repositório

**Files:**
- Create: `src/storage/__init__.py`
- Create: `src/storage/database.py`
- Create: `src/storage/models.py`
- Create: `src/storage/repository.py`
- Test: `tests/test_storage_repository.py`

**Interfaces:**
- Produces: `DatabaseManager`, `AreaModel`, `VineRowModel`, `InspectionModel`, `TreatmentLogModel`, `VineyardRepository` (Spec 4.2 — sem colunas de blur/dimensões; contagens semânticas explícitas `nymph_count..chlorosis_count`; `create_triaged_inspection` idempotente por `client_uuid`; `attach_full_image`; `claim_next_queued_inspection`; `recover_stale_processing`; `complete_consolidation`; `fail_consolidation`; `create_treatment`; `list_treatments`).

- [ ] **Step 1: Write failing tests in `tests/test_storage_repository.py`** -> criação de Área gerando Filas `1..total_rows` + `qr_token` único, idempotência por `client_uuid`, transição `triaged -> queued -> processing -> consolidated`, `recover_stale_processing`.
- [ ] **Step 2: Run test to verify failure**
- [ ] **Step 3: Implement `database.py` (WAL + FK ON), `models.py`, `repository.py`** (todos os type hints resolvidos em runtime!)
- [ ] **Step 4: Run `.venv/bin/pytest tests/test_storage_repository.py tests/test_entities_and_metrics.py -v` (PASS)**
- [ ] **Step 5: Commit** -> `git commit -m "feat(storage): add SQLAlchemy WAL schema and vineyard repository"`

---

#### Task 6: ModelRegistry com Normalização Semântica

**Files:**
- Create: `src/models/registry.py`
- Test: `tests/test_model_registry.py`

**Interfaces:**
- Produces: `LoadedDetector(detector, model_id, model_mode, class_mapping)`, `load_configured_detector(settings)` que garante `YOLODetector` / `ONNXDetector` configurado com `POP04_CLASS_MAP` quando `model_schema == "pop04"` (ou auto-detectado de `names` do modelo) vs `LEGACY_SYNTHETIC_CLASS_MAP` quando `synthetic_3class`, e `model_mode` explícito (`real_5class | synthetic_3class | reference_fallback`).

- [ ] **Step 1: Write failing tests in `tests/test_model_registry.py`** -> validar seleção `reference_fallback`, `synthetic_3class` e `real_5class` + normalização POP 04 vs legado.
- [ ] **Step 2: Run test to verify failure**
- [ ] **Step 3: Implement `src/models/registry.py`**
- [ ] **Step 4: Run test (PASS)**
- [ ] **Step 5: Commit** -> `git commit -m "feat(models): add model registry with POP04 vs legacy semantic mapping"`

---

#### Task 7: Optical Quality Gate com Normalização EXIF

**Files:**
- Create: `src/pipeline/quality_gate.py`
- Test: `tests/test_quality_gate.py`

**Interfaces:**
- Produces: `normalize_image_exif_bgr(image_bytes: bytes) -> np.ndarray` e `OpticalQualityGate.evaluate(image_bytes: bytes, min_side_px: int = 1280, min_blur_variance: float = 60.0) -> Tuple[Optional[np.ndarray], QualityGateResult]`.

- [ ] **Step 1: Write failing tests in `tests/test_quality_gate.py`** -> incluir teste com JPEG contendo tag EXIF Orientation=6 (90° CW) garantindo que `normalize_image_exif_bgr` devolve imagem já rotacionada sem tag EXIF, além de rejeições `invalid_image`, `low_resolution` e `blurry_image`.
- [ ] **Step 2: Run test to verify failure**
- [ ] **Step 3: Implement `src/pipeline/quality_gate.py`** usando `PIL.ImageOps.exif_transpose` + OpenCV Laplacian.
- [ ] **Step 4: Run test (PASS)**
- [ ] **Step 5: Commit** -> `git commit -m "feat(pipeline): add EXIF-normalized optical quality gate"`

---

#### Task 8: FastAPI Bootstrap, PIN 2 Níveis, `/auth/session`, Catálogo, Tratamentos & Mount Estático

**Files:**
- Create: `src/api/__init__.py`
- Create: `src/api/security.py`
- Create: `src/api/schemas.py`
- Create: `src/api/deps.py`
- Create: `src/api/routes_catalog.py`
- Create: `src/api/main.py`
- Test: `tests/test_api_security_and_catalog.py`

**Interfaces:**
- Consumes: `api/openapi-v1.yaml`.
- Produces: `GET /api/v1/health`, `GET /api/v1/auth/session` (`"team" | "analyst" | "open"`), `GET/POST /api/v1/areas`, `GET /api/v1/areas/{id}/rows`, `POST/GET /api/v1/treatments`, mount de `settings.web_dist_dir` (`/`, `/manifest.json`, `/sw.js`, `/assets`) após registrar todos os routers `/api/v1/*` (com fallback seguro se `dist/` ainda não foi compilado).

- [ ] **Step 1: Write failing tests in `tests/test_api_security_and_catalog.py`** -> validar `401`, `403`, `"team" | "analyst" | "open"` em `/auth/session`, criação de áreas/filas e registro de tratamentos conforme `api/openapi-v1.yaml`.
- [ ] **Step 2: Run test to verify failure**
- [ ] **Step 3: Implement `security.py`, `schemas.py`, `deps.py`, `routes_catalog.py`, `main.py`**
- [ ] **Step 4: Run full Sprint 1 suite (`.venv/bin/pytest -v`) -> CHECKPOINT 1 pronto para Dev 2 plugar o PWA real!**
- [ ] **Step 5: Commit** -> `git commit -m "feat(api): add FastAPI core, PIN auth session, catalog/treatments, and dist mount"`

---

### SPRINT 2 — Ingestão, Analytics Opção A, Planilhas/Dataset & Worker (Desbloqueia Checkpoint 2)

#### Task 9: Rotas de Triagem Adaptativa, Upload 50MP & Serviço de Imagem

**Files:**
- Create: `src/api/routes_inspections.py`
- Modify: `src/api/main.py`
- Test: `tests/test_api_inspections.py`

**Interfaces:**
- Produces: `POST /api/v1/inspections/triage`, `PUT /api/v1/inspections/{id}/full-image`, `GET /api/v1/inspections`, `GET /api/v1/inspections/{id}`, `GET /api/v1/inspections/{id}/image?variant=triage|full`.

- [ ] **Step 1: Write failing tests in `tests/test_api_inspections.py`** -> validar `422 {"detail": {"code", "message"}}`, `is_full_image=true` salvando EXIF-normalizado direto em `"queued"`, `is_full_image=false` + `PUT /full-image` (`202` e `200` idempotente), e `GET /image` protegida por PIN de leitura.
- [ ] **Step 2: Run test to verify failure**
- [ ] **Step 3: Implement `src/api/routes_inspections.py` e registrar em `main.py`** (gravando imagens em disco já após `normalize_image_exif_bgr` para 100% de alinhamento com `detections_json`).
- [ ] **Step 4: Run test (PASS)**
- [ ] **Step 5: Commit** -> `git commit -m "feat(api): add adaptive triage, full-image upload, and PIN-protected image endpoint"`

---

#### Task 10: Analytics Opção A por Fila & `Prioridade de Manejo`

**Files:**
- Create: `src/pipeline/row_analytics.py`
- Create: `src/api/routes_analytics.py`
- Modify: `src/api/main.py`
- Test: `tests/test_row_analytics.py`

**Interfaces:**
- Produces: `compute_area_row_analytics(...) -> AreaAnalyticsSummary` e `GET /api/v1/analytics/rows` incluindo `triaged_count`, `consolidated_count`, `sampled_distinct_spots`, `infested_spot_rate`, `row_priority`, `awaiting_reassessment`, e correlação SPAD (`None` se `<2` amostras com SPAD).

- [ ] **Step 1: Write failing tests in `tests/test_row_analytics.py`** -> validar dedup por `plant_spot`, transição `TRATADA (Aguardando Reavaliação)`, reset de ciclo pós-tratamento e cálculo de `triaged_count`/`consolidated_count`.
- [ ] **Step 2: Run test to verify failure**
- [ ] **Step 3: Implement `row_analytics.py` e `routes_analytics.py`**
- [ ] **Step 4: Run test (PASS)**
- [ ] **Step 5: Commit** -> `git commit -m "feat(analytics): implement Option A row aggregation and queue progress metrics"`

---

#### Task 11: Exportador Excel 3 Abas & Dataset ZIP no Padrão POP 04

**Files:**
- Create: `src/reports/__init__.py`
- Create: `src/reports/spreadsheet_exporter.py`
- Create: `src/reports/dataset_exporter.py`
- Create: `src/api/routes_reports.py`
- Modify: `src/api/main.py`
- Test: `tests/test_reports_and_dataset_export.py`

**Interfaces:**
- Produces: `build_agronomic_workbook(...) -> bytes` (`Resumo por Fila`, `Histórico de Coletas`, `Tratamentos Aplicados` com 7d antes/depois ou `"N/D"`), `build_dataset_zip(...) -> bytes` (usando `POP04_EXPORT_NAMES`), `GET /api/v1/reports/spreadsheet.xlsx` (Analyst/Team), `GET /api/v1/datasets/export` (Team only; `403` para Analyst).

- [ ] **Step 1: Write failing tests in `tests/test_reports_and_dataset_export.py`** -> verificar as 3 abas em português, ausência de colunas técnicas (`blur_score`, `width`, `height`), `"N/D"` em SPAD/janelas vazias, e ordem oficial POP 04 (`0=Pcitri_adulto..4=sintoma_clorose`) no `.zip` exportado + bloqueio `403` para `Analyst PIN`.
- [ ] **Step 2: Run test to verify failure**
- [ ] **Step 3: Implement `spreadsheet_exporter.py`, `dataset_exporter.py`, `routes_reports.py`**
- [ ] **Step 4: Run test (PASS)**
- [ ] **Step 5: Commit** -> `git commit -m "feat(reports): add 3-sheet Excel exporter and POP04 dataset zip exporter"`

---

#### Task 12: Worker Assíncrono de Consolidação

**Files:**
- Create: `src/worker/__init__.py`
- Create: `src/worker/consolidation_worker.py`
- Modify: `src/api/main.py` (lifespan condicional via `AGRIVISION_EMBEDDED_WORKER`)
- Test: `tests/test_consolidation_worker.py`

**Interfaces:**
- Produces: `ConsolidationWorker` (`process_one`, `recover_stale_jobs`, `run_forever`) e entrypoint `python -m src.worker.consolidation_worker`.

- [ ] **Step 1: Write failing tests in `tests/test_consolidation_worker.py`** -> validar `queued -> consolidated` com contagens semânticas e `detections_json`, retry até 3 falhas -> `"failed"`, e recuperação de `"processing"` >10 min.
- [ ] **Step 2: Run test to verify failure**
- [ ] **Step 3: Implement `src/worker/consolidation_worker.py` e hook opcional em `src/api/main.py`**
- [ ] **Step 4: Run suíte completa (`.venv/bin/pytest -v`) -> CHECKPOINT 2 pronto!**
- [ ] **Step 5: Commit** -> `git commit -m "feat(worker): add DB consolidation worker with crash recovery"`
