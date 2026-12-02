# AgriVision V1 — Especificação Arquitetural em Duas Trilhas (2 Desenvolvedores)

**Data:** 2026-12-01 (Atualizada em 2026-12-02)  
**Status:** Pronta para Revisão e Divisão da Equipe  
**Repositório Alvo:** `/home/dzati/PycharmProjects/agri-vision-portfolio`  
**Contexto Institucional & Campo:** Pesquisa Aplicada IFSertãoPE (Edital SUAP nº 3268/2026 — *Vitis vinifera* cv. BRS Vitória / Itália, *Planococcus citri*, SPAD-502) evoluída para operação diária em parreirais com **filas horizontais**.

---

## 1. Propósito, Contexto e Ponte entre Pesquisa e Campo

O AgriVision hoje é um protótipo acadêmico em processo único ([app.py](file:///home/dzati/PycharmProjects/agri-vision-portfolio/app.py), Streamlit) validado com folhas sintéticas (`SyntheticVinePestGenerator`), tratamentos experimentais (`T0`–`T3`), 3 classes numéricas e estado efêmero em RAM.

A **V1** transforma esse núcleo validado (`SAHISlicer`, `HyperInferencePipeline`, `border_aware_box_fusion`, `YOLODetector`, `ONNXDetector`, `AgronomicPestAnalyzer`, `PlantIDGroupSplitter`) em um **sistema prático diário de campo e pesquisa**, atendendo simultaneamente:
1. **O operador embaixo da planta (celular via Starlink/4G):** precisa de resposta rápida (1–3s) dizendo apenas se há infestação, o nível MIP e a ação imediata, com tolerância a quedas rápidas de sinal sob a latada e suporte tanto ao Galaxy S25 (50MP/3x) quanto a celulares comuns de campo (8–12MP).
2. **O pesquisador/analista depois da coleta:** precisa transformar os registros organizados por **filas horizontais (`Área → Fila → Ponto`)** em **planilhas Excel (`.xlsx`) legíveis por humanos**, mapas de prioridade por fila (reagindo a tratamentos aplicados), correlação opcional com `SPAD-502` e exportação de fotos reais rotuláveis no padrão oficial do projeto (POP 04 / CVAT).

### O que NÃO entra na V1 (Escopo Controlado)
- App Android/iOS nativo com inferência ONNX offline embarcada (fica para V2 se conectividade rural não bastar).
- Sistema multi-fazenda / SaaS com cadastro de usuários, OAuth, faturamento ou RBAC complexo (V1 atende 1 propriedade/equipe piloto com 2 níveis de PIN compartilhado).
- Treinamento automático ou ferramenta de desenho manual de caixas dentro da interface web (anotação fica no CVAT/Roboflow; treino fica em CLI/notebook seguindo POP 04 + `GroupKFold`).
- Colunas técnicas de qualidade de imagem (`blur_score`, `width`, `height`) em banco analítico ou planilhas humanas.

---

## 2. Por que e Como Estruturamos em Duas Trilhas (Arquitetura de Equipe para 2 Devs)

### Por que NÃO usar cascata sequencial (`A → B → C`) nem fatias verticais?
Ao auditar os planos iniciais para 2 desenvolvedores trabalhando juntos, duas abordagens tradicionais gerariam travamentos graves aqui:
1. **Cascata `A → B → C` trava um dev esperando o outro:** o backend HTTP dependia do domínio/banco (`A`), e o frontend dependia de o backend inteiro estar pronto (`B`).
2. **Fatias verticais colidem nos mesmos arquivos centrais:** se Dev 1 fizesse "Triagem ponta a ponta" e Dev 2 fizesse "Analytics ponta a ponta", ambos alterariam simultaneamente `src/domain/entities.py`, `src/storage/models.py`, `src/storage/repository.py`, `src/api/main.py`, `src/api/schemas.py` e os componentes da tela inicial do PWA. Além disso, [test_runtime_type_hints_all_modules](file:///home/dzati/PycharmProjects/agri-vision-portfolio/tests/test_entities_and_metrics.py#L121-L137) varre **todo** arquivo em `src/` e falha se qualquer anotação falhar em runtime — misturar dois devs editando Python no mesmo pacote aumenta o risco de quebra cruzada.

### Por que escolhemos **Divisão Horizontal (Backend/IA vs. Frontend/PWA) orientada por Contrato OpenAPI First + Trunk-Based**
* **Desacoplamento total desde o Dia 0:** congelando o contrato HTTP/JSON (`api/openapi-v1.yaml`) antes do código, o **Dev 2 (Frontend)** gera os tipos TypeScript automaticamente (`openapi-typescript`) e sobe um **servidor mock local** (MSW ou Prism), trabalhando em velocidade máxima desde o primeiro dia sem esperar o Worker ou o SQLite ficarem prontos.
* **Isolamento limpo de stacks:** **Dev 1** concentra todo o código Python (`src/` — domínio 5 classes, SAHI, OpenCV, SQLAlchemy, FastAPI, Worker, OpenPyXL) e garante o invariante global de tipagem em runtime; **Dev 2** concentra o PWA moderno em `frontend/` (compilado para `src/web/dist/`), a lógica de câmera/canvas/IndexedDB, o proxy Caddy HTTPS e testes E2E mobile.
* **Integração contínua sem surpresas:** branch `main` protegida por PRs curtos (1–2 dias) rodando CI (`.github/workflows/ci.yml`: build frontend + `pytest -v`), com apenas **2 Checkpoints de Integração** previstos.

```text
DIA 0 (2-4h juntos): Congelar api/openapi-v1.yaml + Regras de dono único (main.py / Makefile = Dev 1)
         │
         ├──────────────────────── SPRINT 1 (Paralelo, Zero Bloqueio) ────────────────────────┐
         ▼                                                                                    ▼
[TRILHA 1 — Dev Backend & IA]                                    [TRILHA 2 — Dev Frontend & PWA]
• Domínio 5 classes + normalização POP 04                        • Servidor Mock do OpenAPI congelado
• HyperInferencePipeline (macro vs tile)                         • Projeto frontend/ (Preact+Vite+TS+Tailwind)
• MIP 5 classes + SPAD opcional + SQLite WAL                     • Shell PWA + Workbox (vite-plugin-pwa)
• ModelRegistry + QualityGate + FastAPI Base                     • Gate de PIN (Team/Analyst/Open) + apiClient
• Rotas: /health, /auth/session, /areas,                         • Engine de mídia <=16MP/>16MP + EXIF + idb
  /rows, /treatments + mount src/web/dist/
         │                                                                                    │
         └─────────────────────── CHECKPOINT 1 (Merge + Smoke real c/ make api) ──────────────┘
         │
         ├──────────────────────── SPRINT 2 (Paralelo, Zero Bloqueio) ────────────────────────┐
         ▼                                                                                    ▼
[TRILHA 1 — Dev Backend & IA]                                    [TRILHA 2 — Dev Frontend & PWA]
• POST /triage, PUT /full-image, GET /image                      • Tela de Captura Campo (QR, Ponto +/-, Reticle)
• Worker assíncrono + recovery >10min                            • Cartão MIP + aviso model_mode + erro 422
• Analytics Opção A (ponto distinto + pós-trat.)                 • Modal Tratamento + Pill Pendentes (IndexedDB)
• Excel 3 abas (.xlsx) + Dataset .zip (POP 04)                   • Heatmap de Filas + Gráfico SPAD + Gaveta BBox
                                                                 • deploy/Caddyfile.example + Playwright 390x844
         │                                                                                    │
         └─────────────────────── CHECKPOINT 2 (Desliga Mocks + E2E Real em HTTPS) ──────────┘
```

---

## 3. Decisões Arquiteturais Críticas & Pontos de Atenção Descobertos

### 3.1 Conflito de IDs das 5 Classes: Código Legado vs. POP 04 Oficial (IFSertãoPE)
Na revisão do plano aprovado (**Edital SUAP nº 3268/2026 — POP 04**), identificamos uma inversão entre o código atual e o protocolo oficial de anotação no CVAT:
- **Código sintético existente (`default_config.yaml` / `yolov8_pest_best.pt`):** `0 = nymph`, `1 = adult`, `2 = ovisac`.
- **POP 04 Oficial (CVAT / dataset real BRS Vitória):** `0 = Pcitri_adulto`, `1 = Pcitri_ninfa`, `2 = Pcitri_colonia`, `3 = sintoma_fumagina`, `4 = sintoma_clorose`.

**Decisão Arquitetural (Normalização Semântica):**
1. **Acima da camada `src/models/`, nada usa ID inteiro solto:** banco (`nymph_count`, `adult_count`, `ovisac_count`, `sooty_mold_count`, `chlorosis_count`), API (`counts` por chave semântica), regras MIP e Frontend trabalham exclusivamente com **nomes semânticos canônicos** (`PestClass`).
2. `ModelRegistry` lê o mapa de classes do modelo ativo (ex.: `synthetic_3class` usa `{0: nymph, 1: adult, 2: ovisac}`, enquanto pesos `real_5class` treinados no POP 04 usam `{0: adult, 1: nymph, 2: ovisac, 3: sooty_mold, 4: chlorosis}` ou os nomes embutidos no `.pt`/`.yaml`) e normaliza toda `Detection` para o `PestClass` canônico.
3. Na exportação de dataset (`GET /api/v1/datasets/export`), o padrão de `data.yaml` e `.txt` segue o **POP 04 oficial (`0=Pcitri_adulto, 1=Pcitri_ninfa, 2=Pcitri_colonia, 3=sintoma_fumagina, 4=sintoma_clorose`)** para o bolsista/equipe abrir direto no CVAT sem retrabalho.

### 3.2 Stack de Frontend Escolhida: **Preact + TypeScript + Vite + Tailwind + Workbox + `idb`**
Substituímos a ideia inicial de JS Vanilla "zero-build" por **Preact + TypeScript + Vite** compilado em `src/web/dist/`:
* **Por que é mais robusto e continua levíssimo:** o bundle final fica em **~40–60 KB gzipped** (10× menor que uma única foto de triagem). *(Alternativa aceita se preferirem: React + Vite, ~100–130 KB, igualmente cacheado no Service Worker).*
* **Por que NÃO pesa no VPS:** Node.js roda **apenas no ambiente de dev e no CI** (`npm run build` gera arquivos estáticos em `src/web/dist/`). Em produção, o servidor continua **100% Python (FastAPI + Worker + SQLite) + Caddy**, sem processo Node rodando!
* **Problemas reais que isso elimina em campo:**
  1. `openapi-typescript` gera tipos direto de `api/openapi-v1.yaml` — se o Dev 1 renomear um campo, o build do Dev 2 falha na hora, nunca no meio do parreiral.
  2. `vite-plugin-pwa` (Workbox) gera hashes automáticos no Service Worker, eliminando cache preso de JS velho.
  3. `idb` + `navigator.locks` evitam corridas entre envio automático ao reconectar e clique manual, além de tratar `QuotaExceededError`.

### 3.3 Normalização EXIF entre Mobile `<canvas>` e Worker Python
* No navegador, `createImageBitmap(file)` aplica automaticamente a rotação EXIF e `canvas.toBlob()` gera JPEG já rotacionado **sem** tag EXIF (além de alocar ~200 MB em 50MP — exigir liberação explícita de `bitmap.close()`).
* Já o arquivo bruto enviado em `PUT /full-image` (`> 16 MP`) mantém a tag EXIF do celular.
* **Regra obrigatória:** no backend, `OpticalQualityGate` e `ConsolidationWorker` devem decodificar **sempre** respeitando EXIF (`cv2.imdecode(..., cv2.IMREAD_COLOR)` ou `PIL.ImageOps.exif_transpose` ao salvar/re-orientar antes do SAHI), garantindo que `detections_json`, o desenho na gaveta do PWA e a exportação YOLO/COCO tenham exatamente a mesma orientação!

### 3.4 Correções de Armadilhas do Código Atual e Lacunas de Contrato
1. **`LeafSample` (`src/domain/entities.py:211-212`):** `spad_reading` hoje antecede `image_shape` (sem default). Ao tornar `spad_reading: Optional[float] = None`, reordenar `image_shape` antes de `spad_reading` (ou usar keyword/default compatível) para não gerar `TypeError` de dataclass.
2. **Bug `"MODERADO"` vs `"MODERADA"`:** manter strings consistentes entre `AgronomicPestAnalyzer` (`"MODERADA"`) e clientes (`app.py:362`).
3. **5 Contratos adicionados desde a última revisão:**
   - `GET /api/v1/inspections/{id}/image?variant=triage|full` (protegido por PIN de leitura) para servir imagens de `storage/` à gaveta do painel.
   - `GET /api/v1/auth/session` entregue já na Sprint 1 do Backend (`role: "team" | "analyst" | "open"`).
   - `GET /api/v1/analytics/rows` inclui explicitamente `triaged_count` e `consolidated_count` por fila.
   - Erro `422` do Quality Gate padronizado: `{"detail": {"code": "low_resolution" | "blurry_image" | "invalid_image", "message": "..."}}`.
   - `counts` da API sempre usando chaves semânticas: `{"nymph": int, "adult": int, "ovisac": int, "sooty_mold": int, "chlorosis": int}`.

---

## 4. Especificação Detalhada — Trilha 1 (Dev Backend, IA & Dados)

### Contexto para o Desenvolvedor 1
Você é responsável por toda a inteligência agronômica, integridade científica do projeto IFSertãoPE, persistência de dados, API REST, Worker assíncrono e exportações. **Todo código em `src/` precisa passar em `test_runtime_type_hints_all_modules` (nunca use imports exclusivos de `if TYPE_CHECKING:` nas anotações de função/classe).** O sistema atual ([app.py](file:///home/dzati/PycharmProjects/agri-vision-portfolio/app.py)) continuará funcionando como visualizador técnico de benchmark.

### 4.1 Contrato de Domínio, Taxonomia e Regras MIP (`src/domain/`, `src/pipeline/`)
- **Taxonomia (`PestClass`):** `NYMPH = "planococcus_citri_nymph"`, `ADULT = "planococcus_citri_adult"`, `OVISAC = "planococcus_citri_ovisac"`, `SOOTY_MOLD = "symptom_sooty_mold"`, `CHLOROSIS = "symptom_chlorosis"`.
- **Roteamento SAHI (`HyperInferencePipeline`):** aceita `full_image_only_classes = ("symptom_sooty_mold", "symptom_chlorosis")` (ou IDs mapeados equivalentes) quando `evaluate_full_image=True`, evitando que manchas grandes de fumagina/clorose sejam fatiadas em fragmentos falsos nos tiles 640×640, enquanto `nymph`/`adult`/`ovisac` continuam vindo dos tiles com `border_aware_box_fusion` (BABF).
- **Regras MIP 5 Classes (`AgronomicPestAnalyzer`):**
  Seja `pest_count = nymph + adult + ovisac`:
  1. **`INFESTAÇÃO CRÍTICA (SURTO)`** (`action_required=True`, `infested=True`): `pest_count > 30` **OU** `sooty_mold > 0`.
  2. **`INFESTAÇÃO MODERADA (NÍVEL DE AÇÃO)`** (`action_required=True`, `infested=True`): `(11 <= pest_count <= 30)` **OU** `(1 <= pest_count <= 10 e (ovisac >= 1 ou chlorosis > 0))` (quando `sooty_mold == 0`).
  3. **`INFESTAÇÃO LEVE`** (`action_required=False`, `infested=True`): `1 <= pest_count <= 10` e `ovisac == 0`, `sooty_mold == 0`, `chlorosis == 0`.
  4. **`ALERTA DE INSPEÇÃO (CLOROSE ISOLADA)`** (`action_required=False`, `infested=False`): `pest_count == 0` e `sooty_mold == 0` e `chlorosis > 0`.
  5. **`SÃ / CONTROLE`** (`action_required=False`, `infested=False`): tudo zerado.
- **`SPAD-502` opcional:** padrão `None`; se ausente, `chlorophyll_loss_percent = None`. `analyze_dataset_correlation` ignora amostras sem SPAD e devolve campos de correlação `None` se houver `< 2` amostras válidas.

### 4.2 Banco Relacional (`src/storage/` — SQLAlchemy 2.0 + SQLite WAL)
- **`areas`**: `id`, `name` (unique), `cultivar` (default `"BRS Vitória"`), `total_rows`, `notes`, `created_at`.
- **`vine_rows`**: `id`, `area_id` (FK), `row_number`, `label` (`"Fila 01"`), `planned_spots` (nullable), `qr_token` (unique). Unique `(area_id, row_number)`.
- **`inspections`**: `id`, `client_uuid` (unique p/ idempotência), `area_id`, `row_id`, `plant_spot` (str), `operator_name`, `captured_at`, `spad_reading` (float nullable), `status` (`"triaged" | "queued" | "processing" | "consolidated" | "failed"`), `triage_image_path`, `full_image_path` (nullable), campos `triage_*` e `final_*`, contagens (`nymph_count`, `adult_count`, `ovisac_count`, `sooty_mold_count`, `chlorosis_count`, `total_pest_count`), `detections_json` (coordenadas globais + nomes canônicos), `model_id`, `model_mode` (`"real_5class" | "synthetic_3class" | "reference_fallback"`), `retry_count`, `error_message`, `created_at`, `consolidated_at`. *(Sem colunas de blur ou dimensões técnicas.)*
- **`treatment_logs`**: `id`, `area_id`, `row_id`, `applied_at`, `action_or_product`, `notes`, `operator_name`, `created_at`.

### 4.3 Qualidade Óptica, Segurança PIN, API FastAPI, Worker & Exportadores
1. **Optical Quality Gate (`src/pipeline/quality_gate.py`):** valida antes de inferir: bytes decodificáveis + normalização EXIF, lado maior `>= 1280 px` (`low_resolution`) e variância do Laplaciano `>= AGRIVISION_MIN_BLUR_VARIANCE` (default `60.0`, erro `blurry_image`). Rejeita com HTTP `422` (`{"detail": {"code", "message"}}`).
2. **Segurança 2 Níveis (`src/api/security.py`):** `X-Access-Pin` (ou `?pin=` em leituras):
   - `AGRIVISION_TEAM_PIN`: acesso total (captura, tratamentos, áreas, exportação `.zip`, analytics, `.xlsx`).
   - `AGRIVISION_ANALYST_PIN`: **somente leitura** (`/health`, `/auth/session`, `/areas`, `/rows`, `/inspections`, `/inspections/{id}/image`, `/treatments`, `/analytics/rows`, `/reports/spreadsheet.xlsx`). Em rotas de escrita ou `/datasets/export` devolve `403`.
   - Sem PIN configurado em ambiente `dev`, `/auth/session` retorna `{"role": "open"}`. Em `AGRIVISION_ENV=production`, `AGRIVISION_TEAM_PIN` é obrigatório no boot.
3. **Rotas Principais (`/api/v1/*`):**
   - `GET /health` (`status`, `model_mode`, `model_name`, `supported_classes`, `queue_depth`), `GET /auth/session`.
   - `GET/POST /areas` (cria filas `1..total_rows` com `qr_token`), `GET /areas/{id}/rows`, `GET/POST /treatments`.
   - `POST /inspections/triage` (`triage_image`, `is_full_image: bool`, `client_uuid`, `area_id`, `row_id`, `plant_spot`, `operator_name`, `spad_reading?`, `captured_at?`): se `is_full_image=true` (`<=16MP`), salva imagem original em `storage/raw/`, recorta centro em memória para triagem rápida e grava já como `status="queued"`; se `is_full_image=false` (`>16MP`), grava em `storage/triage/` com `status="triaged"`. Idempotente por `client_uuid`.
   - `PUT /inspections/{id}/full-image`: valida decodificação + EXIF, salva em `storage/raw/`, muda para `"queued"` (`202`), ou retorna `200` se já em processamento/consolidada.
   - `GET /inspections`, `GET /inspections/{id}`, `GET /inspections/{id}/image?variant=triage|full`.
   - `GET /analytics/rows?area_id=&from_date=&to_date=` (**Opção A**): para cada fila, verifica último tratamento `T_last`. Se `T_last > latest_inspection_at`, retorna `row_priority = "TRATADA (Aguardando Reavaliação)"` e `awaiting_reassessment = true`. Caso contrário, considera inspeções consolidadas do ciclo pós-`T_last`, calculando `% Plantas Infestadas` sobre **pontos distintos (`plant_spot`)** pela sua **última inspeção consolidada** (`ALTA` = algum ponto `CRÍTICA` ou `>=30%` com ação necessária; `MÉDIA` = algum `MODERADA` `<30%`; `BAIXA` = apenas `LEVE`/`CLOROSE ISOLADA`; `SEM INTERVENÇÃO`; `SEM COLETAS`). Inclui `triaged_count`, `consolidated_count` e correlação SPAD (`None` se `n < 2`).
   - `GET /reports/spreadsheet.xlsx`: gera em memória via `openpyxl` **3 abas legíveis por humanos** (`Resumo por Fila`, `Histórico de Coletas`, `Tratamentos Aplicados` com média 7d antes vs 7d depois ou `"N/D"`), sem nunca editar arquivo `.xlsx` compartilhado no disco.
   - `GET /datasets/export?format=yolo|coco&area_id=`: gera `.zip` com fotos brutas + pré-anotações no padrão **POP 04** (`0=Pcitri_adulto..4=sintoma_clorose`) + `data.yaml`, pronto para CVAT/Roboflow e futuros splits `GroupKFold`.
4. **Worker Assíncrono (`src/worker/consolidation_worker.py`):** consome fila `"queued"` FIFO, recupera jobs travados em `"processing"` >10 min na inicialização, roda `HyperInferencePipeline(evaluate_full_image=True)` (SAHI 640×640 + BABF), atualiza contagens/veredito finais e tolera até 3 tentativas antes de marcar `"failed"`.
5. **Dono único de `src/api/main.py` e `Makefile`:** monta `src/web/dist/` em `/`, `/manifest.json`, `/sw.js`, `/assets/*` **após** registrar `/api/v1/*`, e expõe `make api` / `make worker`.

---

## 5. Especificação Detalhada — Trilha 2 (Dev Frontend, PWA & Deploy)

### Contexto para o Desenvolvedor 2
Você é responsável por toda a experiência do operador embaixo da planta (mobile-first sob sol/sombra de parreira e Starlink/4G instável), pelo painel analítico do agrônomo/analista, pelo empacotamento PWA offline e pelo deploy HTTPS com Caddy. Você trabalha em paralelo desde o Dia 1 usando tipos gerados de `api/openapi-v1.yaml` e um **servidor mock local** (não precisa rodar PyTorch/YOLO na sua máquina enquanto constrói a UI).

### 5.1 Arquitetura da Stack (`frontend/` → `src/web/dist/`)
- **Stack:** **Preact + TypeScript + Vite + Tailwind CSS + `vite-plugin-pwa` (Workbox) + `idb`** (+ **`uPlot`** para gráfico leve de correlação SPAD/tendência). *(Ou React + Vite se a dupla preferir — mesma arquitetura de build estático).*
- **Contrato Tipado:** script `npm run gen:types` executa `openapi-typescript ../api/openapi-v1.yaml -o src/types/api.generated.ts`. Proibido escrever DTOs manuais paralelos que possam divergir do backend.
- **Build sem Node no VPS:** `npm run build` gera estáticos puros com hash em `../src/web/dist/`, servidos pelo próprio FastAPI em produção.

### 5.2 Segurança, Perfis e Links de Analista (`auth.ts`, `api.ts`)
- Ao abrir, verifica `GET /api/v1/auth/session` (lendo `?pin=` da URL se vier de link compartilhado para analista, salvando em `localStorage` e limpando `?pin=` da barra via `history.replaceState`).
- **Modo `"team"` ou `"open"`:** exibe abas **Captura Campo**, **Tratamento Rápido** e **Painel & Exports (`.xlsx` + `.zip`)**.
- **Modo `"analyst"`:** interface estritamente **somente leitura** (oculta captura, criação de área, lançamento de tratamento e exportação `.zip` de fotos; mantém filtros de Área/Data, Mapa de Filas, Gaveta de Inspeção e download `.xlsx`).
- Todo download (`.xlsx`, `.zip`, `/image`) usa `fetch()` com header `X-Access-Pin` + `URL.createObjectURL()` (nunca links `<a href>` crus que falham na autenticação por header).

### 5.3 Motor de Mídia Adaptativo & Fila Resiliente (`image_prep.ts`, `offline_queue.ts`)
Traduz o rigor do POP 03 para o navegador sem travar celulares comuns:
1. **Captura:** `<input type="file" accept="image/*" capture="environment">` com seletor rápido de `Operador` (`localStorage`), `Área`, `Fila` (suporta deep-link de QR Code `?area=1&row=4`), `Ponto` (`+/-` formatado `P01..P99`) e `SPAD-502` opcional.
2. **Preparo Adaptativo por Resolução (`16_000_000` px):**
   - Decodifica via `createImageBitmap(file)` dentro de bloco `try/finally` chamando `bitmap.close()` imediatamente após desenhar no `<canvas>` (evita vazamento de ~200 MB RAM em fotos 50MP).
   - **Se `width * height > 16_000_000` (ex.: S25 50MP):** extrai recorte central nativo `<= 1280×1280` (JPEG 0.90, ~300–500 KB, zero downscaling) para `POST /triage` (`is_full_image=false`) e guarda o arquivo bruto para upload em 2º plano via `PUT /full-image`. Exibe mira visual sutil orientando o operador a centralizar a colônia/sintoma e lembrete leve da lente 3x / proporção 4:3.
   - **Se `width * height <= 16_000_000` (ex.: celular 8–12MP de campo):** **não** corta as bordas; envia a foto inteira em resolução nativa (JPEG 0.92, ~1.5–4 MB) uma única vez com `is_full_image=true`, economizando metade do tráfego e evitando perder ninfas periféricas.
3. **Tratamento de Erro `422` (Quality Gate):** quando o backend responder `422` (`low_resolution` ou `blurry_image`), exibe instrução clara em português (*"Foto desfocada ou muito pequena — aproxime mais a câmera (10–15 cm), limpe a lente e segure firme"*) e **não** enfileira a foto ruim no IndexedDB.
4. **Fila `IndexedDB` (`idb` + `navigator.locks`):**
   - Apenas erros de rede/timeout (`503`/offline) gravam o item na fila local (`pending_triage` → transiciona atomicamente para `pending_full_image` após `POST /triage` devolver `inspection_id`, descartando o `triageBlob` para liberar espaço).
   - Trata `QuotaExceededError` com alerta claro ao operador; exibe pílula *"Pendentes de envio (N)"* e sincroniza automaticamente ao voltar `online` ou via botão *"Sincronizar agora"*, protegido por `navigator.locks` contra disparos duplicados.

### 5.4 UX de Veredito, Heatmap de Filas e Deploy HTTPS (`capture_view`, `analytics_view`, `Caddy`)
- **Cartão de Veredito embaixo da planta:** alto contraste para sol forte, fonte grande, mostra só **Infestada? + Nível MIP + Ação recomendada** e banner discreto de honestidade sempre que `model_mode !== "real_5class"` (*"Modelo demonstrativo/referência — validar em campo"*).
- **Painel de Filas (Desktop & Mobile):**
  - Tabela Heatmap horizontal (`Fila 01 .. Fila N`) com `% Plantas Infestadas`, pior nível do ciclo atual, badge de prioridade (`ALTA`, `MÉDIA`, `BAIXA`, `TRATADA`, `SEM INTERVENÇÃO`) e progresso da consolidação (`triaged_count` / `consolidated_count`).
  - Gaveta de detalhe da inspeção carregando `GET /api/v1/inspections/{id}/image` com overlay SVG/Canvas das 5 classes (usando nomes canônicos).
  - Gráfico leve (`uPlot`) de correlação SPAD × Pragas exibido quando `n >= 2` amostras têm SPAD.
- **Deploy HTTPS (`deploy/Caddyfile.example`):** template mínimo de reverse proxy Caddy com TLS automático (obrigatório para `navigator.serviceWorker` funcionar em celulares acessando VPS público), proxy de `/api/*` e `/` para `uvicorn` (`127.0.0.1:8000`) com suporte a upload de 50 MB.
- **Testes:** testes de componente + **Playwright mobile (`390×844`)** cobrindo fluxo offline/online contra mock, bloqueio `422`, RBAC visual do `Analyst PIN` e ausência de overflow horizontal.

---

## 6. Critérios de Pronto nos Checkpoints de Integração

| Marco | Condição de Aceite (Evidência Objetiva) |
| :--- | :--- |
| **Dia 0** | `api/openapi-v1.yaml` revisado por ambos e na `main`; tipos TS gerados sem erros; dono de `main.py` e `Makefile` confirmado. |
| **Checkpoint 1** | `make api` sobe com SQLite WAL; `pytest` verde; PWA abre em `/` com PIN Gate (`team`, `analyst`, `open`), cria Área/Filas reais e enfileira foto localmente no `IndexedDB` quando offline. |
| **Checkpoint 2** | Ciclo completo em HTTPS (Caddy): `>16MP` (triagem + full-image) e `<=16MP` (envio único) → Worker consolida → Heatmap atualiza por ponto distinto → Registro de tratamento muda fila para `TRATADA` → Download `.xlsx` (3 abas humanas limpas) + `.zip` (POP 04) validados. |
