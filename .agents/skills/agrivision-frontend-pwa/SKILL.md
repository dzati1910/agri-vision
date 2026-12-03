---
name: agrivision-frontend-pwa
description: >-
  Use ao construir, atualizar ou testar o PWA mobile do AgriVision, a UI em
  Preact/Vite TypeScript, captura de câmera/preparo em canvas, fila de sincronização
  offline no IndexedDB, visualizações de heatmap por fila ou configuração de deploy HTTPS com Caddy.
---

# Fluxo do PWA Mobile de Campo do AgriVision

## Responsabilidades Principais
1. **Tipos Contract-First e Limite de Trilha:**
   - Nunca escreva DTOs TypeScript da API manualmente. Gere tipos estritamente via `npm run gen:types` a partir de `api/openapi-v1.yaml` e execute o servidor mock do Vite (`VITE_USE_MOCK=true npm run dev`) enquanto PRs de backend estiverem em andamento.
   - Mantenha todas as edições de código-fonte dentro de `frontend/` e `deploy/` (`src/web/dist/` é estritamente saída compilada de build). Nunca edite arquivos Python sob `src/` ou `Makefile` diretamente; coordene alterações de backend via `api/openapi-v1.yaml` e a Trilha 1.
2. **Pipeline Adaptativo de Mídia de Campo (`<= 16 MP` vs `> 16 MP`):**
   - Capture via `<input type="file" accept="image/*" capture="environment">`.
   - Decodifique via `createImageBitmap(file)` dentro de `try/finally`, chamando `bitmap.close()` imediatamente após desenhar no `<canvas>` e revogando ObjectURLs para evitar picos de ~200 MB de RAM no celular.
   - Se `width * height > 16_000_000` (ex.: Galaxy S25 50MP): extraia um recorte central em resolução nativa (`<= 1280x1280`, JPEG `0.90`, zero downscale), envie `is_full_image=false` para `POST /api/v1/inspections/triage`, exiba uma mira visual central sutil + dicas do POP 03 (4:3 nativo, Otimizador de Cena desligado, lente 3x) e envie o arquivo bruto via `PUT /api/v1/inspections/{id}/full-image`.
   - Se `width * height <= 16_000_000` (ex.: celulares de campo de 8–12MP): mantenha o quadro inteiro da folha (JPEG `0.92`, zero downscale) e envie uma única vez com `is_full_image=true` para preservar pragas nas bordas sem um segundo upload `PUT /full-image`.
3. **Resiliência Offline (`idb` + Workbox):**
   - Enfileire APENAS falhas de rede, timeouts e respostas transitórias `502`/`503`/`504` no `IndexedDB`. NUNCA enfileire HTTP `400`, `401`, `403`, `413` ou `422` (`low_resolution` / `blurry_image` / `invalid_image`): em `422`, exiba orientação em português para refazer a foto; em `401`/`403`, limpe o PIN salvo e solicite novamente; em `400`/`413`, exiba feedback de erro acionável.
   - Proteja execuções de flush da fila com `navigator.locks` e capture `QuotaExceededError`. Apenas faça a transição `pending_triage -> pending_full_image` (descartando `triageBlob`) para `is_full_image === false` (`> 16 MP`) após `inspection_id` retornar; `is_full_image === true` conclui em uma única etapa.
   - Configure `vite-plugin-pwa` (Workbox) com `NetworkOnly` para `/api/v1/*` e rotas `?pin=`; emita os arquivos estáticos de produção em `src/web/dist/` (sem runtime Node em produção).
4. **Controle de Acesso e UI Voltada para Humanos:**
   - Interprete links `?pin=` na inicialização, persista em `localStorage` e remova `?pin=` via `history.replaceState`. Envie `X-Access-Pin` (quando presente; omita quando `role === "open"` sem PIN) em todo `fetch()`, incluindo carregamentos de Blob/ObjectURL para `.xlsx`, `.zip` e `/api/v1/inspections/{id}/image` (nunca `<a href download>` ou `<img src="/api/v1/...">` crus; revogue ObjectURLs de imagem ao fechar a gaveta).
   - Trate `role === "open"` de forma idêntica a `"team"`; no modo `"analyst"`, oculte captura, registro de tratamento, criação de área e exportação `.zip` de dataset.
   - Organize a captura de campo e os heatmaps em torno de `Área -> Fila -> Ponto`, renderize `SPAD-502` ausente como `"N/D"`, identifique classes pelos nomes semânticos `PestClass` (nunca IDs inteiros hardcoded), exiba banners de `model_mode !== "real_5class"` com clareza e nunca exiba métricas de baixo nível de blur/resolução em tabelas analíticas ou exportações.

## Checklist de Verificação
- Execute `cd frontend && npm run gen:types && npm test && npm run typecheck && npm run build` e verifique a saída limpa em `src/web/dist/`.
- Execute testes Playwright em viewport mobile (`390x844`) cobrindo a ramificação de upload `<=16MP` vs `>16MP`, sincronização da fila offline/online, UX de rejeição sem enfileiramento no `422`, isolamento `analyst` vs `open`/`team`, downloads autenticados via Blob, banner de `model_mode` e zero overflow horizontal.
