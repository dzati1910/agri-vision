# AgriVision V1 — Trilha 1 (Dev Backend, IA & Dados) — Plano de Implementação

> **Para agentes executores:** SUB-SKILL OBRIGATÓRIA: Use superpowers:subagent-driven-development (recomendado) ou superpowers:executing-plans para implementar este plano tarefa por tarefa. Os passos usam a sintaxe de checkbox (`- [ ]`) para acompanhamento.

**Objetivo:** Implementar integralmente a Trilha 1 do AgriVision V1: normalização semântica das 5 classes (compatível com POP 04 oficial e pesos legados), roteamento macro/tiles no SAHI, regras MIP com SPAD opcional, persistência SQLAlchemy WAL, normalização EXIF + Quality Gate, API FastAPI conforme `api/openapi-v1.yaml`, Worker assíncrono, Excel 3 abas e exportador de dataset POP 04.

**Arquitetura:** Todo o domínio, visão computacional, armazenamento e HTTP vivem em `src/`, mantendo compatibilidade com [app.py](file:///home/dzati/PycharmProjects/agri-vision-portfolio/app.py) e testes existentes. Dev 1 detém exclusividade sobre `src/`, `requirements.txt`, `pyproject.toml` e `Makefile` para evitar colisões com Dev 2 (que trabalha em `frontend/`).

**Stack Técnica:** Python >=3.11, FastAPI, Uvicorn, SQLAlchemy >=2.0 (SQLite WAL), OpenCV + Pillow (`ImageOps.exif_transpose`), OpenPyXL, Pytest, HTTPX.

**Especificação:** [docs/superpowers/specs/2026-12-01-agrivision-v1-design.md](file:///home/dzati/PycharmProjects/agri-vision-portfolio/docs/superpowers/specs/2026-12-01-agrivision-v1-design.md)  
**Contrato:** `api/openapi-v1.yaml` (Dia 0)

## Restrições Globais

- **Invariante de CI (`test_runtime_type_hints_all_modules`):** todo módulo em `src/` deve resolver `typing.get_type_hints()` em runtime; nunca usar imports só dentro de `if TYPE_CHECKING:` nas assinaturas.
- **Normalização semântica das 5 classes:** pesos sintéticos legados usam `0=nymph, 1=adult, 2=ovisac`; POP 04 oficial (CVAT) usa `0=Pcitri_adulto, 1=Pcitri_ninfa, 2=Pcitri_colonia, 3=sintoma_fumagina, 4=sintoma_clorose`. Acima de `src/models/`, tudo opera por `PestClass` semântico (`nymph`, `adult`, `ovisac`, `sooty_mold`, `chlorosis`).
- **Normalização EXIF:** decodificar e normalizar orientação antes de rodar `OpticalQualityGate`, `HyperInferencePipeline` e gravar `full_image_path` para evitar caixas giradas 90° em relação ao `<canvas>` do PWA.
- **Sem colunas técnicas no banco/Excel:** `blur_score`, `width`, `height` não entram em `inspections` nem no `.xlsx`.
- **Dono exclusivo:** `src/api/main.py` e `Makefile` pertencem a esta trilha (incluindo mount estático de `src/web/dist/` na Sprint 1).

## Foco de Revisão

- `LeafSample` em `src/domain/entities.py` não pode quebrar ordem de campos ao tornar `spad_reading: Optional[float] = None`, e `app.py:362` (`"MODERADO"` vs `"MODERADA"`) deve ser corrigido sem quebrar `AppTest` — fixado na Tarefa 2 & Tarefa 4.
- `ModelRegistry` mapeia corretamente tanto pesos legados (`0=nymph, 1=adult`) quanto POP 04 (`0=adult, 1=nymph`) para `PestClass` canônicos, e exportação YOLO `.zip` sai sempre na ordem POP 04 — fixado na Tarefa 6 & Tarefa 11.
- `OpticalQualityGate` aplica normalização EXIF, rejeita `<1280px` ou blur `< min_blur_variance` com HTTP `422 {"detail": {"code", "message"}}` antes de tocar no banco — fixado na Tarefa 7 & Tarefa 9.
- `GET /api/v1/inspections/{id}/image?variant=triage|full` respeita PIN de leitura e retorna `404` se `full` ainda não foi enviado — fixado na Tarefa 9.
- `RowAnalytics` implementa Opção A (`plant_spot` distinto mais recente no ciclo pós-tratamento + `TRATADA (Aguardando Reavaliação)` + `triaged_count`/`consolidated_count`) — fixado na Tarefa 10.

---

### SPRINT 1 — Núcleo, Dados & API Base (Desbloqueia Checkpoint 1)

#### Tarefa 1: Dependências, Settings e Alvos do `Makefile`

**Arquivos:**
- Modificar: `requirements.txt:1-15`
- Modificar: `pyproject.toml:14-29`
- Modificar: `Makefile:1-32`
- Criar: `src/config/__init__.py`
- Criar: `src/config/settings.py`
- Teste: `tests/test_settings.py`

**Interfaces:**
- Produz: `Settings` dataclass e `get_settings() -> Settings` em `src/config/settings.py` (`env`, `database_url`, `storage_dir`, `web_dist_dir`, `model_backend`, `model_path`, `onnx_path`, `model_schema` `"auto"|"pop04"|"legacy_synthetic"`, `is_field_trained`, `embedded_worker`, `team_pin`, `analyst_pin`, `min_blur_variance`, `min_image_side_px`).

- [ ] **Passo 1:** Atualizar `requirements.txt` e `pyproject.toml` adicionando `fastapi>=0.115.0`, `uvicorn[standard]>=0.30.0`, `python-multipart>=0.0.9`, `sqlalchemy>=2.0.30`, `openpyxl>=3.1.2`, `httpx>=0.27.0`, `pillow>=10.0.0`.
- [ ] **Passo 2:** Atualizar `Makefile` adicionando `api` (`uvicorn src.api.main:app --host 0.0.0.0 --port 8000`) e `worker` (`python -m src.worker.consolidation_worker`), corrigindo também a menção obsoleta a `47` testes no `help`.
- [ ] **Passo 3: Escrever teste que falha em `tests/test_settings.py`**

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

- [ ] **Passo 4: Rodar teste para confirmar que falha** -> `.venv/bin/pytest tests/test_settings.py -v` (FAIL `ModuleNotFoundError`)
- [ ] **Passo 5: Implementar `src/config/settings.py`** -> validar `min_blur_variance >= 0`, `min_image_side_px >= 640`, exigir `team_pin` quando `env == "production"`.
- [ ] **Passo 6: Rodar teste para confirmar que passa** -> `.venv/bin/pytest tests/test_settings.py -v` (PASS)
- [ ] **Passo 7: Commit** -> `git commit -m "chore(config): add V1 deps, settings, and Makefile api/worker targets"`

---

#### Tarefa 2: Normalização Semântica 5 Classes (Legado vs POP 04)

**Arquivos:**
- Modificar: `src/domain/entities.py:13-22,202-223`
- Modificar: `configs/default_config.yaml:25-33`
- Modificar: `src/models/yolo_detector.py:22-35`
- Modificar: `src/models/onnx_detector.py:29-43`
- Modificar: `src/data/yolo_parser.py:100-115`
- Modificar: `src/data/coco_parser.py:23-35`
- Modificar: `src/utils/visualizer.py:19-25,54-57`
- Teste: `tests/test_entities_and_metrics.py`

**Interfaces:**
- Produz em `src/domain/entities.py`:
  - `PestClass` (5 membros: `NYMPH`, `ADULT`, `OVISAC`, `SOOTY_MOLD = "symptom_sooty_mold"`, `CHLOROSIS = "symptom_chlorosis"`)
  - `LEGACY_SYNTHETIC_CLASS_MAP: Dict[int, str]` (`0=nymph, 1=adult, 2=ovisac, 3=sooty_mold, 4=chlorosis`)
  - `POP04_CLASS_MAP: Dict[int, str]` (`0=adult, 1=nymph, 2=ovisac, 3=sooty_mold, 4=chlorosis`)
  - `POP04_EXPORT_NAMES: Dict[int, str]` (`{0: "Pcitri_adulto", 1: "Pcitri_ninfa", 2: "Pcitri_colonia", 3: "sintoma_fumagina", 4: "sintoma_clorose"}`)
  - `normalize_class_name(raw_name: str) -> str` (traduz `"Pcitri_adulto"`/`"adult"` -> `PestClass.ADULT.value`, etc.)
  - `SYMPTOM_CLASS_NAMES: Tuple[str, ...] = (PestClass.SOOTY_MOLD.value, PestClass.CHLOROSIS.value)`
  - `LeafSample` com `spad_reading: Optional[float] = None` **após** `image_shape` (ou com defaults seguros sem quebrar construtores posicionais existentes onde `spad_reading` é passado).

- [ ] **Passo 1: Escrever teste que falha em `tests/test_entities_and_metrics.py`**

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

- [ ] **Passo 2: Rodar teste para confirmar que falha** -> `.venv/bin/pytest tests/test_entities_and_metrics.py -v`
- [ ] **Passo 3: Implementar atualizações preservando `LeafSample(sample_id, plant_id, treatment, spad_reading, image_shape)` posicional**
  *(Dica: colocar `image_shape: Tuple[int, int, int] = (0, 0, 0)` com default para manter a ordem posicional de `spad_reading: Optional[float] = None` sem quebrar nenhum teste existente!)* Atualizar `CLASS_COLORS` por `class_name` e `class_id`, mantendo compatibilidade dos testes atuais.
- [ ] **Passo 4: Rodar testes** -> `.venv/bin/pytest tests/test_entities_and_metrics.py tests/test_parsers.py -v` (PASS)
- [ ] **Passo 5: Commit** -> `git commit -m "feat(domain): add 5-class semantic normalization bridging legacy and POP04 IDs"`

---

#### Tarefa 3: Roteamento Macro vs. Tiles no `HyperInferencePipeline`

**Arquivos:**
- Modificar: `src/pipeline/hyper_inference.py:37-110`
- Teste: `tests/test_pipeline_integration.py`

**Interfaces:**
- Consome: `SYMPTOM_CLASS_NAMES`, `normalize_class_name` (`src/domain/entities.py`).
- Produz: `HyperInferencePipeline(..., full_image_only_classes: Optional[Sequence[str]] = SYMPTOM_CLASS_NAMES)` filtrando por `normalize_class_name(det.class_name)` nos tiles sempre que `should_eval_full` for `True`.

- [ ] **Passo 1: Escrever teste que falha em `tests/test_pipeline_integration.py`** -> verificar que detecções de `symptom_sooty_mold` vindas dos tiles são descartadas quando `evaluate_full_image=True`, mantendo as da passada inteira e mantendo `nymph` dos tiles (independentemente de o class_id ser POP 04 ou legado).
- [ ] **Passo 2: Rodar teste para confirmar falha**
- [ ] **Passo 3: Implementar filtragem por nome semântico normalizado da classe em `src/pipeline/hyper_inference.py`**
- [ ] **Passo 4: Rodar `tests/test_pipeline_integration.py` (PASS)**
- [ ] **Passo 5: Commit** -> `git commit -m "feat(pipeline): filter macro symptom classes by semantic name on full pass"`

---

#### Tarefa 4: Motor MIP 5 Classes, SPAD Opcional & Correção do Badge no `app.py`

**Arquivos:**
- Modificar: `src/pipeline/agronomic_analyzer.py:17-160`
- Modificar: `app.py:361-368` (corrigir `"MODERADO"` -> `"MODERAD"`)
- Teste: `tests/test_agronomic_analyzer.py`

**Interfaces:**
- Produz: `PestCounts` dataclass (`nymph`, `adult`, `ovisac`, `sooty_mold`, `chlorosis`, property `total_pests`) e `AgronomicPestAnalyzer.evaluate_detections(detections, spad_reading=None) -> InfestationSeverity` + compatibilidade posicional `evaluate_sample_severity(detected_pests, spad_reading=None, *, counts: Optional[PestCounts] = None)`.

- [ ] **Passo 1: Escrever testes que falham em `tests/test_agronomic_analyzer.py`** -> testar as 5 regras determinísticas (Spec 4.1), `spad_reading=None` (`chlorophyll_loss_percent is None`), `analyze_dataset_correlation` ignorando `None` e retornando correlação `None` quando `<2` válidos.
- [ ] **Passo 2: Rodar teste para confirmar falha**
- [ ] **Passo 3: Implementar atualizações em `agronomic_analyzer.py` e corrigir `app.py:362`**
- [ ] **Passo 4: Rodar `.venv/bin/pytest tests/test_agronomic_analyzer.py tests/test_pipeline_integration.py -v` (PASS)**
- [ ] **Passo 5: Commit** -> `git commit -m "feat(agronomy): implement 5-class MIP rules, optional SPAD, and app badge fix"`

---

#### Tarefa 5: Schema SQLAlchemy WAL & Repositório

**Arquivos:**
- Criar: `src/storage/__init__.py`
- Criar: `src/storage/database.py`
- Criar: `src/storage/models.py`
- Criar: `src/storage/repository.py`
- Teste: `tests/test_storage_repository.py`

**Interfaces:**
- Produz: `DatabaseManager`, `AreaModel`, `VineRowModel`, `InspectionModel`, `TreatmentLogModel`, `VineyardRepository` (Spec 4.2 — sem colunas de blur/dimensões; contagens semânticas explícitas `nymph_count..chlorosis_count`; `create_triaged_inspection` idempotente por `client_uuid`; `attach_full_image`; `claim_next_queued_inspection`; `recover_stale_processing`; `complete_consolidation`; `fail_consolidation`; `create_treatment`; `list_treatments`).

- [ ] **Passo 1: Escrever testes que falham em `tests/test_storage_repository.py`** -> criação de Área gerando Filas `1..total_rows` + `qr_token` único, idempotência por `client_uuid`, transição `triaged -> queued -> processing -> consolidated`, `recover_stale_processing`.
- [ ] **Passo 2: Rodar teste para confirmar falha**
- [ ] **Passo 3: Implementar `database.py` (WAL + FK ON), `models.py`, `repository.py`** (todos os type hints resolvidos em runtime!)
- [ ] **Passo 4: Rodar `.venv/bin/pytest tests/test_storage_repository.py tests/test_entities_and_metrics.py -v` (PASS)**
- [ ] **Passo 5: Commit** -> `git commit -m "feat(storage): add SQLAlchemy WAL schema and vineyard repository"`

---

#### Tarefa 6: ModelRegistry com Normalização Semântica

**Arquivos:**
- Criar: `src/models/registry.py`
- Teste: `tests/test_model_registry.py`

**Interfaces:**
- Produz: `LoadedDetector(detector, model_id, model_mode, class_mapping)`, `load_configured_detector(settings)` que garante `YOLODetector` / `ONNXDetector` configurado com `POP04_CLASS_MAP` quando `model_schema == "pop04"` (ou auto-detectado de `names` do modelo) vs `LEGACY_SYNTHETIC_CLASS_MAP` quando `synthetic_3class`, e `model_mode` explícito (`real_5class | synthetic_3class | reference_fallback`).

- [ ] **Passo 1: Escrever testes que falham em `tests/test_model_registry.py`** -> validar seleção `reference_fallback`, `synthetic_3class` e `real_5class` + normalização POP 04 vs legado.
- [ ] **Passo 2: Rodar teste para confirmar falha**
- [ ] **Passo 3: Implementar `src/models/registry.py`**
- [ ] **Passo 4: Rodar teste (PASS)**
- [ ] **Passo 5: Commit** -> `git commit -m "feat(models): add model registry with POP04 vs legacy semantic mapping"`

---

#### Tarefa 7: Optical Quality Gate com Normalização EXIF

**Arquivos:**
- Criar: `src/pipeline/quality_gate.py`
- Teste: `tests/test_quality_gate.py`

**Interfaces:**
- Produz: `normalize_image_exif_bgr(image_bytes: bytes) -> np.ndarray` e `OpticalQualityGate.evaluate(image_bytes: bytes, min_side_px: int = 1280, min_blur_variance: float = 60.0) -> Tuple[Optional[np.ndarray], QualityGateResult]`.

- [ ] **Passo 1: Escrever testes que falham em `tests/test_quality_gate.py`** -> incluir teste com JPEG contendo tag EXIF Orientation=6 (90° CW) garantindo que `normalize_image_exif_bgr` devolve imagem já rotacionada sem tag EXIF, além de rejeições `invalid_image`, `low_resolution` e `blurry_image`.
- [ ] **Passo 2: Rodar teste para confirmar falha**
- [ ] **Passo 3: Implementar `src/pipeline/quality_gate.py`** usando `PIL.ImageOps.exif_transpose` + OpenCV Laplacian.
- [ ] **Passo 4: Rodar teste (PASS)**
- [ ] **Passo 5: Commit** -> `git commit -m "feat(pipeline): add EXIF-normalized optical quality gate"`

---

#### Tarefa 8: FastAPI Bootstrap, PIN 2 Níveis, `/auth/session`, Catálogo, Tratamentos & Mount Estático

**Arquivos:**
- Criar: `src/api/__init__.py`
- Criar: `src/api/security.py`
- Criar: `src/api/schemas.py`
- Criar: `src/api/deps.py`
- Criar: `src/api/routes_catalog.py`
- Criar: `src/api/main.py`
- Teste: `tests/test_api_security_and_catalog.py`

**Interfaces:**
- Consome: `api/openapi-v1.yaml`.
- Produz: `GET /api/v1/health`, `GET /api/v1/auth/session` (`"team" | "analyst" | "open"`), `GET/POST /api/v1/areas`, `GET /api/v1/areas/{id}/rows`, `POST/GET /api/v1/treatments`, mount de `settings.web_dist_dir` (`/`, `/manifest.json`, `/sw.js`, `/assets`) após registrar todos os routers `/api/v1/*` (com fallback seguro se `dist/` ainda não foi compilado).

- [ ] **Passo 1: Escrever testes que falham em `tests/test_api_security_and_catalog.py`** -> validar `401`, `403`, `"team" | "analyst" | "open"` em `/auth/session`, criação de áreas/filas e registro de tratamentos conforme `api/openapi-v1.yaml`.
- [ ] **Passo 2: Rodar teste para confirmar falha**
- [ ] **Passo 3: Implementar `security.py`, `schemas.py`, `deps.py`, `routes_catalog.py`, `main.py`**
- [ ] **Passo 4: Rodar suíte completa da Sprint 1 (`.venv/bin/pytest -v`) -> CHECKPOINT 1 pronto para Dev 2 plugar o PWA real!**
- [ ] **Passo 5: Commit** -> `git commit -m "feat(api): add FastAPI core, PIN auth session, catalog/treatments, and dist mount"`

---

### SPRINT 2 — Ingestão, Analytics Opção A, Planilhas/Dataset & Worker (Desbloqueia Checkpoint 2)

#### Tarefa 9: Rotas de Triagem Adaptativa, Upload 50MP & Serviço de Imagem

**Arquivos:**
- Criar: `src/api/routes_inspections.py`
- Modificar: `src/api/main.py`
- Teste: `tests/test_api_inspections.py`

**Interfaces:**
- Produz: `POST /api/v1/inspections/triage`, `PUT /api/v1/inspections/{id}/full-image`, `GET /api/v1/inspections`, `GET /api/v1/inspections/{id}`, `GET /api/v1/inspections/{id}/image?variant=triage|full`.

- [ ] **Passo 1: Escrever testes que falham em `tests/test_api_inspections.py`** -> validar `422 {"detail": {"code", "message"}}`, `is_full_image=true` salvando EXIF-normalizado direto em `"queued"`, `is_full_image=false` + `PUT /full-image` (`202` e `200` idempotente), e `GET /image` protegida por PIN de leitura.
- [ ] **Passo 2: Rodar teste para confirmar falha**
- [ ] **Passo 3: Implementar `src/api/routes_inspections.py` e registrar em `main.py`** (gravando imagens em disco já após `normalize_image_exif_bgr` para 100% de alinhamento com `detections_json`).
- [ ] **Passo 4: Rodar teste (PASS)**
- [ ] **Passo 5: Commit** -> `git commit -m "feat(api): add adaptive triage, full-image upload, and PIN-protected image endpoint"`

---

#### Tarefa 10: Analytics Opção A por Fila & `Prioridade de Manejo`

**Arquivos:**
- Criar: `src/pipeline/row_analytics.py`
- Criar: `src/api/routes_analytics.py`
- Modificar: `src/api/main.py`
- Teste: `tests/test_row_analytics.py`

**Interfaces:**
- Produz: `compute_area_row_analytics(...) -> AreaAnalyticsSummary` e `GET /api/v1/analytics/rows` incluindo `triaged_count`, `consolidated_count`, `sampled_distinct_spots`, `infested_spot_rate`, `row_priority`, `awaiting_reassessment`, e correlação SPAD (`None` se `<2` amostras com SPAD).

- [ ] **Passo 1: Escrever testes que falham em `tests/test_row_analytics.py`** -> validar dedup por `plant_spot`, transição `TRATADA (Aguardando Reavaliação)`, reset de ciclo pós-tratamento e cálculo de `triaged_count`/`consolidated_count`.
- [ ] **Passo 2: Rodar teste para confirmar falha**
- [ ] **Passo 3: Implementar `row_analytics.py` e `routes_analytics.py`**
- [ ] **Passo 4: Rodar teste (PASS)**
- [ ] **Passo 5: Commit** -> `git commit -m "feat(analytics): implement Option A row aggregation and queue progress metrics"`

---

#### Tarefa 11: Exportador Excel 3 Abas & Dataset ZIP no Padrão POP 04

**Arquivos:**
- Criar: `src/reports/__init__.py`
- Criar: `src/reports/spreadsheet_exporter.py`
- Criar: `src/reports/dataset_exporter.py`
- Criar: `src/api/routes_reports.py`
- Modificar: `src/api/main.py`
- Teste: `tests/test_reports_and_dataset_export.py`

**Interfaces:**
- Produz: `build_agronomic_workbook(...) -> bytes` (`Resumo por Fila`, `Histórico de Coletas`, `Tratamentos Aplicados` com 7d antes/depois ou `"N/D"`), `build_dataset_zip(...) -> bytes` (usando `POP04_EXPORT_NAMES`), `GET /api/v1/reports/spreadsheet.xlsx` (Analyst/Team), `GET /api/v1/datasets/export` (Team only; `403` para Analyst).

- [ ] **Passo 1: Escrever testes que falham em `tests/test_reports_and_dataset_export.py`** -> verificar as 3 abas em português, ausência de colunas técnicas (`blur_score`, `width`, `height`), `"N/D"` em SPAD/janelas vazias, e ordem oficial POP 04 (`0=Pcitri_adulto..4=sintoma_clorose`) no `.zip` exportado + bloqueio `403` para `Analyst PIN`.
- [ ] **Passo 2: Rodar teste para confirmar falha**
- [ ] **Passo 3: Implementar `spreadsheet_exporter.py`, `dataset_exporter.py`, `routes_reports.py`**
- [ ] **Passo 4: Rodar teste (PASS)**
- [ ] **Passo 5: Commit** -> `git commit -m "feat(reports): add 3-sheet Excel exporter and POP04 dataset zip exporter"`

---

#### Tarefa 12: Worker Assíncrono de Consolidação

**Arquivos:**
- Criar: `src/worker/__init__.py`
- Criar: `src/worker/consolidation_worker.py`
- Modificar: `src/api/main.py` (lifespan condicional via `AGRIVISION_EMBEDDED_WORKER`)
- Teste: `tests/test_consolidation_worker.py`

**Interfaces:**
- Produz: `ConsolidationWorker` (`process_one`, `recover_stale_jobs`, `run_forever`) e entrypoint `python -m src.worker.consolidation_worker`.

- [ ] **Passo 1: Escrever testes que falham em `tests/test_consolidation_worker.py`** -> validar `queued -> consolidated` com contagens semânticas e `detections_json`, retry até 3 falhas -> `"failed"`, e recuperação de `"processing"` >10 min.
- [ ] **Passo 2: Rodar teste para confirmar falha**
- [ ] **Passo 3: Implementar `src/worker/consolidation_worker.py` e hook opcional em `src/api/main.py`**
- [ ] **Passo 4: Rodar suíte completa (`.venv/bin/pytest -v`) -> CHECKPOINT 2 pronto!**
- [ ] **Passo 5: Commit** -> `git commit -m "feat(worker): add DB consolidation worker with crash recovery"`
