---
name: agrivision-backend-ai
description: >-
  Use ao implementar, depurar ou revisar o backend Python do AgriVision,
  endpoints FastAPI, persistência SQLAlchemy, inferência SAHI/YOLO/ONNX,
  exportações de Excel/dataset ou pipelines de treinamento e bioestatística da pesquisa IFSertãoPE.
---

# Fluxo de Backend & IA do AgriVision

## Responsabilidades Principais
1. **Alinhamento com Contrato e Especificação:** Antes de alterar `src/`, verifique `api/openapi-v1.yaml` e `docs/superpowers/specs/2026-12-01-agrivision-v1-design.md`. Leia [pop-ifsertaope.md](./references/pop-ifsertaope.md) sempre que mexer em parsers de dataset, exportações CVAT, scripts de treinamento ou fluxos de SPAD/bioestatística.
2. **Invariante de Type-Hint em Runtime:** Todo tipo usado em anotações dentro de `src/` DEVE ser importado e resolvível em runtime (nunca proteja tipos anotados atrás de `if TYPE_CHECKING:`). Verifique com `.venv/bin/pytest tests/test_entities_and_metrics.py -v`.
3. **5 Classes, Honestidade do Modelo e Normalização EXIF:**
   - Sempre normalize a orientação EXIF (`PIL.ImageOps.exif_transpose` / `cv2.imdecode`) antes de executar `OpticalQualityGate`, inferência SAHI ou persistir `full_image_path`.
   - Roteie sintomas macro (`symptom_sooty_mold`, `symptom_chlorosis`) por meio de `evaluate_full_image=True` (`full_image_only_classes`), mantendo pragas milimétricas (`nymph`, `adult`, `ovisac`) em tiles 640x640 do SAHI + BABF.
   - Mapeamento canônico `PestClass` <-> POP 04: `planococcus_citri_adult`=`Pcitri_adulto`, `planococcus_citri_nymph`=`Pcitri_ninfa`, `planococcus_citri_ovisac`=`Pcitri_colonia`, `symptom_sooty_mold`=`sintoma_fumagina`, `symptom_chlorosis`=`sintoma_clorose`. Traduza IDs inteiros no `ModelRegistry` para que POP 04 (`0=adulto`) e sintético legado (`0=nymph`) nunca colidam acima de `src/models/`. Exporte datasets YOLO `.zip` estritamente na ordem POP 04 (`0..4`).
   - Sempre propague `model_mode` (`real_5class`, `synthetic_3class`, `reference_fallback`) para API, DB e Excel. Nunca inicialize fine-tuning POP 04 de 5 classes a partir de pesos legados de 3 classes `yolov8_pest_best.*` sem reinicialização explícita da class-head.
4. **API em Duas Velocidades e Segurança de Planilhas:**
   - Rejeite uploads ilegíveis, `<1280px` ou desfocados no `OpticalQualityGate` com HTTP `422 {"detail": {"code", "message"}}` antes de tocar em linhas do DB.
   - Ingestão adaptativa de triagem: quando `is_full_image=true` (`<=16MP`), armazene a imagem normalizada por EXIF diretamente em `storage/raw/` com `status="queued"` e faça triagem de um recorte central em RAM; quando `is_full_image=false` (`>16MP`), armazene o recorte central em `storage/triage/` com `status="triaged"` aguardando `PUT /api/v1/inspections/{id}/full-image`.
   - Mantenha schemas de DB e pastas de trabalho `.xlsx` puramente agronômicos/legíveis; nunca persista ou exporte QUAISQUER métricas de câmera/ingestão (`blur_score`, `laplacian_var`, `width`, `image_width`, `height`, `camera_model`, etc.). Nunca grave arquivos `.xlsx` compartilhados em disco — faça stream de pastas de trabalho de 3 abas via `BytesIO` (`openpyxl`) e calcule prioridades por fila da Opção A a partir dos últimos estados consolidados por `plant_spot` distinto pós-tratamento.
5. **Disciplina do Pipeline de Pesquisa (SUAP 3268/2026):**
   - Preserve o parsing/auditabilidade de `P[Planta]_D[Dia]_T[Tratamento]_[MODALIDADE]_[Seq].jpg` para dados de laboratório; para capturas de campo (`Área -> Fila -> Ponto`), derive o `plant_id` canônico `f"{area_id}:{row_id}:{plant_spot}"` para que `PlantIDGroupSplitter` (`GroupKFold` 70% treino / 15% val / 15% teste cego por `plant_id`) nunca faça fallback para IDs por imagem nem misture plantas entre splits.
   - Trate `spad_reading` como `Optional[float] = None` (nunca substitua por `0.0` ou `48.0`; renderize `N/D` quando ausente, ignore `None` na correlação e retorne estatísticas `None` quando `< 2` amostras válidas).

## Checklist de Verificação
- Execute `.venv/bin/pytest -v` (confirme que `test_runtime_type_hints_all_modules`, `test_openapi_contract.py` e `test_streamlit_app_caching_and_sample_switching` passam).
- Verifique se qualquer edição de schema da API atualiza `api/openapi-v1.yaml` no mesmo PR.
