# AgriVision V1 — Trilha 2 (Dev Frontend, PWA & Deploy) — Plano de Implementação

> **Para agentes executores:** SUB-SKILL OBRIGATÓRIA: Use superpowers:subagent-driven-development (recomendado) ou superpowers:executing-plans para implementar este plano tarefa por tarefa. Os passos usam a sintaxe de checkbox (`- [ ]`) para acompanhamento.

**Objetivo:** Construir a aplicação web mobile-first PWA em **Preact + TypeScript + Vite + Tailwind + Workbox + `idb` + `uPlot`** dentro de `frontend/`, gerando artefatos estáticos leves (~40–60 KB gzipped) em `src/web/dist/`, com geração automática de tipos do OpenAPI, captura adaptativa `<=16MP`/`>16MP`, fila offline resiliente, painel analítico por filas horizontais, gaveta de inspeção visual, template HTTPS Caddy e testes E2E Playwright mobile (`390×844`).

**Arquitetura:** Dev 2 trabalha 100% desacoplado do Python/YOLO na Sprint 1 e Sprint 2 usando tipos gerados de `api/openapi-v1.yaml` e um servidor mock local. Node.js é usado **exclusivamente em build/CI** (`npm run build -> src/web/dist/`); o servidor VPS de produção permanece 100% Python + Caddy.

**Stack Técnica:** Preact + TypeScript, Vite, Tailwind CSS, `vite-plugin-pwa` (Workbox), `idb`, `uPlot`, `openapi-typescript`, MSW/mock local, Playwright, Caddy.

**Especificação:** [docs/superpowers/specs/2026-12-01-agrivision-v1-design.md](file:///home/dzati/PycharmProjects/agri-vision-portfolio/docs/superpowers/specs/2026-12-01-agrivision-v1-design.md)  
**Contrato:** `api/openapi-v1.yaml` (Dia 0)

## Restrições Globais

- **Proibido DTO manual:** toda interface de API vem de `npm run gen:types` (`openapi-typescript ../api/openapi-v1.yaml -o src/types/api.generated.ts`).
- **Não editar arquivos Python da Trilha 1:** nunca tocar em `src/api/`, `src/storage/`, `src/domain/`, `src/pipeline/` ou `Makefile` sem alinhar no checkpoint com Dev 1.
- **Memória 50MP no celular:** sempre usar `try/finally` com `bitmap.close()` após `createImageBitmap(file)` e `URL.revokeObjectURL()` para não estourar ~200 MB de RAM por foto.
- **RBAC rigoroso na UI:** tratar `role === "open"` igual a `"team"`; quando `role === "analyst"`, esconder captura, criação de área, registro de tratamento e export `.zip`.
- **Erro `422` não vai para fila offline:** rejeições do Optical Quality Gate mostram instrução clara para refazer a foto e nunca entram no `IndexedDB`.
- **Autenticação por Header:** todo download (`.xlsx`, `.zip`, `/image`) deve usar `fetch()` com `X-Access-Pin` + `Blob` URL (nunca `<a href>` cru).

## Foco de Revisão

- Imagens `<= 16_000_000` px disparam `POST /triage` com `is_full_image=true` sem cortar bordas; imagens `> 16_000_000` px extraem recorte central nativo `<=1280x1280` (`is_full_image=false`) e enviam `fullBlob` via `PUT /full-image` — fixado na Tarefa 3.
- Perda de rede durante `POST /triage` ou `PUT /full-image` persiste no `IndexedDB` (`idb`), transiciona atomicamente `pending_triage -> pending_full_image` ao receber `inspection_id` (descartando `triageBlob`), protege flushes com `navigator.locks` e trata `QuotaExceededError` — fixado na Tarefa 3.
- `?pin=` na URL faz login automático e é removido imediatamente da barra do navegador via `history.replaceState` — fixado na Tarefa 2.
- Workbox (`vite-plugin-pwa`) configura `NetworkOnly` para `/api/v1/*` e URLs com `?pin=` para nunca servir JSON/Excel desatualizado do cache — fixado na Tarefa 1.
- Viewport mobile `390×844` (Galaxy S25) renderiza captura, cartão MIP e Heatmap sem overflow horizontal e respeita modo `analyst` somente leitura — fixado na Tarefa 6.

---

### SPRINT 1 — Projeto Vite/Preact, Mock OpenAPI, Auth & Engine de Mídia Offline (Paralelo com Trilha 1)

#### Tarefa 1: Bootstrap `frontend/` (Preact + TS + Vite + Tailwind + Workbox) & Geração de Tipos

**Arquivos:**
- Criar: `frontend/package.json`
- Criar: `frontend/tsconfig.json`
- Criar: `frontend/vite.config.ts`
- Criar: `frontend/index.html`
- Criar: `frontend/src/main.tsx`
- Criar: `frontend/src/app.tsx`
- Criar: `frontend/src/styles/index.css`
- Criar: `frontend/src/types/api.generated.ts` (gerado via `openapi-typescript`)

- [ ] **Passo 1: Inicializar `frontend/package.json` e `vite.config.ts`**

Configurar `build.outDir: "../src/web/dist"`, `build.emptyOutDir: true`, scripts `dev`, `gen:types` (`openapi-typescript ../api/openapi-v1.yaml -o src/types/api.generated.ts`), `typecheck` (`tsc --noEmit`), `build` (`npm run gen:types && tsc --noEmit && vite build`), e `vite-plugin-pwa` com manifest `AgriVision Campo` (`display: "standalone"`), `runtimeCaching` com `NetworkOnly` em `/^\/api\//` e `ignoreURLParametersMatching` seguro (nunca cachear `/api/v1/*`).

- [ ] **Passo 2: Gerar tipos e validar build inicial**

Executar: `cd frontend && npm install && npm run gen:types && npm run typecheck && npm run build`
Esperado: PASS, emitindo `src/web/dist/index.html` e `src/web/dist/sw.js` (< 60 KB gzipped).

- [ ] **Passo 3: Commit** -> `git commit -m "feat(frontend): bootstrap Preact Vite TypeScript PWA with OpenAPI typegen"`

---

#### Tarefa 2: Servidor Mock Local, `apiClient` Autenticado & Gate de PIN

**Arquivos:**
- Criar: `frontend/src/mocks/mockServer.ts` (ou MSW / Vite dev middleware lendo fixtures alinhadas ao `api/openapi-v1.yaml`)
- Criar: `frontend/src/services/api.ts`
- Criar: `frontend/src/services/auth.ts`
- Criar: `frontend/src/components/PinGate.tsx`
- Teste: `frontend/src/services/auth.test.ts`

**Interfaces:**
- Consome: `paths`, `components` de `frontend/src/types/api.generated.ts`.
- Produz: `apiClient` (`setPin`, `getPin`, `fetchJson`, `fetchBlobDownload`, `fetchAuthenticatedImageUrl`), `resolveInitialSession()`, `canWrite(role)` (`role === "team" || role === "open"`).

- [ ] **Passo 1: Escrever teste unitário que falha em `frontend/src/services/auth.test.ts`** (usando `vitest`)

Testar que `?pin=ANALYST123` grava no `localStorage`, chama `history.replaceState` limpando `?pin=` da URL, que `canWrite("analyst") === false` e `canWrite("open") === true`, e que `fetchBlobDownload` anexa `X-Access-Pin`.

- [ ] **Passo 2: Rodar teste para confirmar falha** -> `cd frontend && npm test`
- [ ] **Passo 3: Implementar `mockServer.ts`, `api.ts`, `auth.ts`, `PinGate.tsx`**

Incluir toggles fáceis no modo mock (`VITE_USE_MOCK=true`) para simular `422 blurry_image`, `401/403` PIN, `offline` e transição `triaged -> consolidated`.

- [ ] **Passo 4: Rodar testes unitários + build** -> `cd frontend && npm test && npm run build` (PASS)
- [ ] **Passo 5: Commit** -> `git commit -m "feat(frontend): add OpenAPI mock server, PIN gate, and authenticated Blob client"`

---

#### Tarefa 3: Preparação Adaptativa de Imagem (`<=16MP` vs `>16MP`) & Fila `IndexedDB` (`idb`)

**Arquivos:**
- Criar: `frontend/src/services/imagePrep.ts`
- Criar: `frontend/src/services/offlineQueue.ts`
- Teste: `frontend/src/services/imagePrep.test.ts`
- Teste: `frontend/src/services/offlineQueue.test.ts`

**Interfaces:**
- Produz:
  - `prepareImageForUpload(file: File | Blob) -> Promise<{isFullImage: boolean, triageBlob: Blob, fullBlob: Blob | null, clientUuid: string}>` (`16_000_000` px threshold, `bitmap.close()` em `try/finally`, recorte central `<= 1280×1280` sem downscale quando `> 16MP`).
  - `OfflineQueue` baseado em `idb` (`enqueueTriage`, `flushQueue`, `getPendingCount`) com `navigator.locks`, tratamento explícito de `QuotaExceededError`, transição atômica `pending_triage -> pending_full_image` (descartando `triageBlob`), e remoção imediata sem re-tentativa quando backend retorna HTTP `422`.

- [ ] **Passo 1: Escrever testes que falham em `imagePrep.test.ts` e `offlineQueue.test.ts`** (cobrindo ramificação `<=16MP` vs `>16MP`, `bitmap.close()` chamado mesmo em erro, `422` removendo item da fila e `online` mutex).
- [ ] **Passo 2: Rodar testes para confirmar falha** -> `cd frontend && npm test`
- [ ] **Passo 3: Implementar `imagePrep.ts` e `offlineQueue.ts`**
- [ ] **Passo 4: Rodar testes + build** -> `cd frontend && npm test && npm run build` (PASS) -> **CHECKPOINT 1 (integrar `src/web/dist/` com `make api` da Trilha 1!)**
- [ ] **Passo 5: Commit** -> `git commit -m "feat(frontend): add adaptive 16MP media prep and locked IndexedDB sync queue"`

---

### SPRINT 2 — Telas de Campo, Heatmap de Filas, Deploy Caddy & E2E (Paralelo com Sprint 2 da Trilha 1)

#### Tarefa 4: Tela de Captura Mobile, Cartão MIP, Aviso `model_mode` & Modal de Tratamento

**Arquivos:**
- Criar: `frontend/src/views/CaptureView.tsx`
- Criar: `frontend/src/components/MipVerdictCard.tsx`
- Criar: `frontend/src/components/TreatmentModal.tsx`
- Criar: `frontend/src/components/PendingSyncPill.tsx`

- [ ] **Passo 1: Implementar `CaptureView.tsx` com UX do campo (POP 03 simplificado)**
  - Operador (`localStorage`), Área, Fila (lendo `?area=&row=` de QR Code), Ponto (`+/-` formatado `P01..P99`), `SPAD-502` opcional.
  - Câmera `<input type="file" accept="image/*" capture="environment">` + guia visual de enquadramento central + dica rápida (*"4:3 nativo, Otimizador de Cena desligado; em celular comum aproxime 10–15 cm"*).
  - Cartão de Veredito MIP em alto contraste para sol forte, banner discreto quando `model_mode !== "real_5class"`, mensagem clara em erro `422`, e modal de 2 toques para `POST /api/v1/treatments`.
- [ ] **Passo 2: Escrever testes de componente para estado `422`, `model_mode`, e envio 2 etapas**
- [ ] **Passo 3: Rodar `cd frontend && npm test && npm run typecheck`** (PASS)
- [ ] **Passo 4: Commit** -> `git commit -m "feat(frontend): implement mobile field capture view, MIP card, and treatment modal"`

---

#### Tarefa 5: Painel Analítico por Filas, Gaveta Visual 5 Classes, Gráfico `uPlot` & Downloads Blob

**Arquivos:**
- Criar: `frontend/src/views/AnalyticsView.tsx`
- Criar: `frontend/src/components/RowHeatmapTable.tsx`
- Criar: `frontend/src/components/InspectionDrawer.tsx`
- Criar: `frontend/src/components/SpadChart.tsx`
- Modificar: `frontend/src/app.tsx` (navegação por abas respeitando `role === "analyst"`)

- [ ] **Passo 1: Implementar `RowHeatmapTable.tsx` e `AnalyticsView.tsx`**
  - Filtros de Área e Data, tabela por `row_number` mostrando `% Plantas Infestadas`, pior nível do ciclo, `triaged_count / consolidated_count` e badge de `Prioridade de Manejo` (`ALTA`, `MÉDIA`, `BAIXA`, `TRATADA`, `SEM INTERVENÇÃO`).
  - Botão **"Baixar Planilha Excel (.xlsx)"** para `team`/`analyst`/`open`, e **"Exportar Dataset POP 04 (.zip)"** visível apenas em `team`/`open`.
- [ ] **Passo 2: Implementar `InspectionDrawer.tsx` e `SpadChart.tsx`**
  - Carregar `GET /api/v1/inspections/{id}/image` via `fetchAuthenticatedImageUrl` (revogando ObjectURL ao fechar!), desenhar overlay das caixas das 5 classes por nome canônico (`PestClass`).
  - Renderizar gráfico leve `uPlot` de Pragas × SPAD apenas quando `spad_correlation !== null`.
- [ ] **Passo 3: Rodar `cd frontend && npm test && npm run typecheck && npm run build`** (PASS)
- [ ] **Passo 4: Commit** -> `git commit -m "feat(frontend): add row heatmap analytics, inspection drawer, uPlot SPAD chart, and exports"`

---

#### Tarefa 6: Deploy HTTPS (`Caddyfile`), CI Frontend & Suíte Playwright Mobile (`390×844`)

**Arquivos:**
- Criar: `deploy/Caddyfile.example`
- Criar: `frontend/tests/e2e/mobile-field.spec.ts`
- Modificar: `.github/workflows/ci.yml` (combinado com Dev 1 para rodar `npm ci && npm run build` antes de `pytest`)

- [ ] **Passo 1: Criar `deploy/Caddyfile.example`** com TLS automático para domínio do VPS, proxy reverso para `127.0.0.1:8000` e `request_body { max_size 60MB }`.
- [ ] **Passo 2: Criar testes Playwright `frontend/tests/e2e/mobile-field.spec.ts` (`viewport: { width: 390, height: 844 }`)**
  - Fluxo `Team` contra mock: cria/seleciona área/fila, simula falha de rede -> verifica `Pendentes (1)` -> restaura rede -> verifica sincronização automática e cartão MIP.
  - Fluxo `422`: verifica mensagem de foto desfocada/pequena e `Pendentes (0)`.
  - Fluxo `?pin=<ANALYST_PIN>`: verifica ausência de controles de captura/tratamento/ZIP, presença do Heatmap e download `.xlsx`.
  - Verificar `document.documentElement.scrollWidth <= window.innerWidth` (zero overflow horizontal no Galaxy S25).
- [ ] **Passo 3: Executar E2E contra servidor preview + mock e atualizar `.github/workflows/ci.yml`** -> CHECKPOINT 2 contra `make api` + `make worker` reais!
- [ ] **Passo 4: Commit** -> `git commit -m "chore(deploy,test): add Caddy HTTPS template, CI frontend build, and Playwright mobile E2E"`
