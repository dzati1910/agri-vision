# Guardrails do Workspace AgriVision

## Invariantes Científicos e de Domínio (IFSertãoPE SUAP 3268/2026)
- **Alvo e Layout:** *Planococcus citri* em videira (BRS Vitória / Itália). As operações de campo da V1 organizam as videiras como `Área -> Fila (horizontal) -> Ponto/Planta`; `SPAD-502` é opcional (`NULL` / `N/D` quando ausente, nunca `0.0` ou `48.0`).
- **Normalização Semântica das 5 Classes (CRÍTICO):** Pesos sintéticos legados (`output/models/yolov8_pest_best.*`) usavam `0=nymph, 1=adult, 2=ovisac`, enquanto o protocolo oficial IFSertãoPE POP 04 no CVAT usa `0=Pcitri_adulto, 1=Pcitri_ninfa, 2=Pcitri_colonia, 3=sintoma_fumagina, 4=sintoma_clorose`. Acima de `src/models/`, SEMPRE mapeie e persista pelo nome semântico canônico (`PestClass`), nunca faça hardcode de IDs inteiros de classe na API, DB, regras MIP ou UI.
- **Honestidade do Modelo:** Sempre exponha `model_mode` (`real_5class`, `synthetic_3class`, `reference_fallback`). Nunca apresente predições sintéticas ou de fallback morfológico como inteligência validada em campo.
- **Anti-Data-Leakage:** Splits de dataset para treino/validação/teste cego DEVEM agrupar estritamente pelo `plant_id` biológico (`GroupKFold`, nunca splits aleatórios por imagem).

## Regras de Engenharia e Legibilidade Humana
- **Contract-First (2 Devs):** Trate `api/openapi-v1.yaml` como a fonte única de verdade entre a Trilha 1 (Backend/IA) e a Trilha 2 (Frontend/PWA). Nunca renomeie campos da API sem atualizar o contrato OpenAPI primeiro.
- **Saídas Voltadas para Humanos:** Mantenha `README.md` conciso como um cartão de projeto, e mantenha relatórios Excel `.xlsx` puramente agronômicos/legíveis (nunca adicione colunas técnicas de câmera como `blur_score`, `width`, `height` ao DB/planilhas).
- **Sem Escritas Concorrentes em Excel:** Nunca faça append em um arquivo `.xlsx` compartilhado em disco a cada upload; sempre armazene a fonte da verdade em SQLite/PostgreSQL e gere o stream `.xlsx` dinamicamente na leitura.
- **Type Hints em Runtime (`src/`):** Todo módulo sob `src/` deve resolver `typing.get_type_hints()` em runtime (verificado por `tests/test_entities_and_metrics.py`); nunca proteja tipos anotados atrás de `if TYPE_CHECKING:`.
- **Fluxo Git:** Nunca faça push direto na `main` nem retroceda datas de commits; use feature branches curtas e PRs com Conventional Commits (`feat:`, `fix:`, `docs:`, `chore:`, `ci:`, `test:`).
- **Convenção de Idioma (PT-BR / Inglês Técnico):** A partir da V1, escreva descrições de commit, comentários de código, docstrings e textos voltados ao usuário em Português (BR), mantendo identificadores de código (`VineRow`, `area_id`) e chaves de schema OpenAPI em Inglês. Comentários/docstrings legados em inglês devem permanecer intactos em PRs de feature e ser tratados em um único PR dedicado apenas à tradução.
