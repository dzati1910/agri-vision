# AgriVision V1 — Dia 0 (Contrato OpenAPI First & Setup Compartilhado) — Plano de Implementação

> **Para agentes executores:** SUB-SKILL OBRIGATÓRIA: Use superpowers:subagent-driven-development (recomendado) ou superpowers:executing-plans para implementar este plano tarefa por tarefa. Os passos usam a sintaxe de checkbox (`- [ ]`) para acompanhamento.

**Objetivo:** Congelar o contrato HTTP/JSON compartilhado (`api/openapi-v1.yaml`), fechar as 5 lacunas de integração entre backend e frontend e destravar trabalho 100% paralelo entre Dev 1 (Backend/IA) e Dev 2 (Frontend/PWA) desde a Sprint 1.

**Arquitetura:** Um único arquivo OpenAPI 3.1 (`api/openapi-v1.yaml`) atua como fonte única de verdade para modelos FastAPI/Pydantic (Trilha 1) e tipos TypeScript gerados por `openapi-typescript` + servidor mock (Trilha 2). Nenhuma lógica de produto ou banco é escrita aqui — apenas contrato, validações de schema e definição de donos de arquivo.

**Stack Técnica:** OpenAPI 3.1 (YAML), Python `pyyaml`, Node/npx (`@redocly/cli` ou `openapi-typescript` na Trilha 2).

**Especificação:** [docs/superpowers/specs/2026-12-01-agrivision-v1-design.md](file:///home/dzati/PycharmProjects/agri-vision-portfolio/docs/superpowers/specs/2026-12-01-agrivision-v1-design.md)

## Restrições Globais

- Todo endpoint sob `/api/v1/*` usa chaves semânticas para contagens (`{"nymph", "adult", "ovisac", "sooty_mold", "chlorosis"}`), nunca IDs inteiros crus.
- Dono exclusivo de `src/api/main.py` e `Makefile` na integração: **Dev 1**.
- Nunca expor colunas técnicas de imagem (`blur_score`, `width`, `height`) em payloads analíticos ou planilhas.

## Foco de Revisão

- `422` do Optical Quality Gate deve estar formalizado no OpenAPI como `{"detail": {"code": "low_resolution" | "blurry_image" | "invalid_image", "message": "..."}}` — fixado na Tarefa 1.
- `GET /api/v1/auth/session` deve declarar exatamente `"team" | "analyst" | "open"` — fixado na Tarefa 1.
- `GET /api/v1/inspections/{id}/image?variant=triage|full` deve existir no contrato para a gaveta de revisão do painel — fixado na Tarefa 1.
- `GET /api/v1/analytics/rows` deve declarar explicitamente `triaged_count`, `consolidated_count`, `sampled_distinct_spots`, `infested_spot_rate` e `row_priority` — fixado na Tarefa 1.
- `POST /api/v1/inspections/triage` deve declarar `is_full_image: boolean` e `client_uuid: string` — fixado na Tarefa 1.

---

### Tarefa 1: Congelar Contrato `api/openapi-v1.yaml` e Validar Estrutura

**Arquivos:**
- Criar: `api/openapi-v1.yaml`
- Criar: `tests/test_openapi_contract.py`

**Interfaces:**
- Produz: `api/openapi-v1.yaml` cobrindo todos os endpoints:
  - `GET /api/v1/health`
  - `GET /api/v1/auth/session`
  - `GET /api/v1/areas`, `POST /api/v1/areas`, `GET /api/v1/areas/{area_id}/rows`
  - `POST /api/v1/treatments`, `GET /api/v1/treatments`
  - `POST /api/v1/inspections/triage` (inclui `is_full_image`, `client_uuid`, resposta `201` e erro `422` `QualityGateError`)
  - `PUT /api/v1/inspections/{inspection_id}/full-image` (`202` / `200`)
  - `GET /api/v1/inspections`, `GET /api/v1/inspections/{inspection_id}`, `GET /api/v1/inspections/{inspection_id}/image`
  - `GET /api/v1/analytics/rows` (inclui `triaged_count`, `consolidated_count`, `spad_correlation` nullable)
  - `GET /api/v1/reports/spreadsheet.xlsx` (binário `application/vnd.openxmlformats-officedocument.spreadsheetml.sheet`)
  - `GET /api/v1/datasets/export` (binário `application/zip`)

- [ ] **Passo 1: Escrever teste que valida as chaves obrigatórias do contrato (`tests/test_openapi_contract.py`)**

```python
from pathlib import Path
import yaml


def test_openapi_v1_contract_covers_required_paths_and_schemas():
    spec_path = Path("api/openapi-v1.yaml")
    assert spec_path.exists()
    doc = yaml.safe_load(spec_path.read_text(encoding="utf-8"))

    assert doc["openapi"].startswith("3.")
    paths = doc["paths"]
    required_paths = [
        "/api/v1/health",
        "/api/v1/auth/session",
        "/api/v1/areas",
        "/api/v1/areas/{area_id}/rows",
        "/api/v1/treatments",
        "/api/v1/inspections/triage",
        "/api/v1/inspections/{inspection_id}/full-image",
        "/api/v1/inspections",
        "/api/v1/inspections/{inspection_id}",
        "/api/v1/inspections/{inspection_id}/image",
        "/api/v1/analytics/rows",
        "/api/v1/reports/spreadsheet.xlsx",
        "/api/v1/datasets/export",
    ]
    for p in required_paths:
        assert p in paths, f"Missing path in OpenAPI contract: {p}"

    schemas = doc["components"]["schemas"]
    assert "PestCounts" in schemas
    assert set(schemas["PestCounts"]["properties"].keys()) == {
        "nymph", "adult", "ovisac", "sooty_mold", "chlorosis"
    }
    assert "QualityGateErrorResponse" in schemas
    assert "RowSummary" in schemas
    assert {"triaged_count", "consolidated_count", "row_priority"} <= set(
        schemas["RowSummary"]["properties"].keys()
    )
    assert "SessionRoleResponse" in schemas
    assert set(schemas["SessionRoleResponse"]["properties"]["role"]["enum"]) == {
        "team", "analyst", "open"
    }
```

- [ ] **Passo 2: Rodar teste para confirmar falha inicial**

Executar: `.venv/bin/pytest tests/test_openapi_contract.py -v`
Esperado: FAIL (`AssertionError` — `api/openapi-v1.yaml` ainda não existe)

- [ ] **Passo 3: Criar `api/openapi-v1.yaml` completo revisado pelos 2 devs**

Definir segurança `ApiKeyAuth` via header `X-Access-Pin` (`PinQueryAuth` via `?pin=` para leitura), `PestCounts`, `QualityGateErrorResponse` (`detail: {code, message}`), `TriageResponse`, `InspectionDetail`, `RowSummary`, `AreaAnalyticsResponse`, `TreatmentOut`.

- [ ] **Passo 4: Rodar teste de contrato**

Executar: `.venv/bin/pytest tests/test_openapi_contract.py -v`
Esperado: PASS

- [ ] **Passo 5: Commit conjunto na branch de feature / `main` para destravar Sprint 1**

```bash
git add api/openapi-v1.yaml tests/test_openapi_contract.py
git commit -m "docs(api): freeze OpenAPI v1 contract for parallel dev tracks"
```
