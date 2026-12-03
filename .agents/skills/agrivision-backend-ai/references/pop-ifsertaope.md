# Referência do Protocolo de Pesquisa Aprovado IFSertãoPE (Edital SUAP nº 3268/2026)

- **Instituição:** IFSertãoPE – Campus Petrolina Zona Rural (CPZR), Labs: Proteção de Plantas & IFEduca4.0.
- **Orientador:** Prof. Daniel Amaral | **Vigência:** 2026-09-01 a 2027-08-31.
- **Alvo:** *Planococcus citri* (Risso) em *Vitis vinifera* (BRS Vitória / Itália); previne perda de seiva, *fumagina* por honeydew (*Capnodium* sp.) e transmissão de vírus GLD.

## Resumo dos POPs
- **POP 01 (Colônia Estoque):** Abóboras *Cucumis maximo* cv. 'Jacarezinho' desinfetadas em hipoclorito de sódio 0,25% (20 min), barreira de fuga com vaselina sólida renovada a cada 3 dias, inoculadas com 15–20 fêmeas adultas via pincel nº 0, ciclo de ~28 dias a 25 ± 2 °C, 70 ± 10% UR, fotoperíodo de 12h.
- **POP 02 (Delineamento Experimental DIC & SPAD-502):**
  - 4 tratamentos (`T0`: controle 0 insetos; `T1`: 5–10 ninfas; `T2`: 20–30 indivíduos; `T3`: >50 indivíduos/colônia), mínimo de 8 plantas em vaso por tratamento (`P01`–`P32`).
  - Avaliações semanais em `D0, D7, D14, D21, D28` DPI; SPAD-502 medido em 3–5 pontos no terço médio da folha marcada (evitando nervuras primárias espessas), registrando média e desvio padrão.
- **POP 03 (Protocolo de Câmera Galaxy S25):**
  - Desativar o *Otimizador de Cena* (*Scene Optimizer*) da Samsung (evita suavização da cera branca das ninfas); usar proporção nativa **4:3** (sem recorte 16:9).
  - **Modalidade A (Macro):** lente teleobjetiva 3x a 15–25 cm (evita sombra do celular); cartão de escala métrica de 10 mm nas 5 primeiras fotos/dia.
  - **Modalidade B (Visão Geral de Campo):** folha inteira/contexto a 30–50 cm nos ângulos 0°, 30° e 45°.
  - Máscara obrigatória de nome de arquivo em laboratório: `P[PlantaID]_D[DiaPosInfestacao]_T[Tratamento]_[MODALIDADE]_[NumSequencial].jpg` (ex.: `P08_D14_T2_MACRO_003.jpg`).
- **POP 04 (Taxonomia de 5 Classes no CVAT & Split Anti-Vazamento):**
  - `0`: `Pcitri_adulto` (2–4 mm oval, 18 pares de filamentos cerosos laterais)
  - `1`: `Pcitri_ninfa` (< 1,5 mm, móvel/fixa, branco-amarelada, cera incipiente)
  - `2`: `Pcitri_colonia` (aglomerados densos e massas de ovos/ovissacos com indivíduos indistinguíveis)
  - `3`: `sintoma_fumagina` (camada preta/escura de fumagina sobre o limbo foliar)
  - `4`: `sintoma_clorose` (manchas cloróticas amarelas/despigmentadas próximas aos sítios de alimentação)
  - **Split Padrão-Ouro (GroupKFold por `plant_id`):** Treino 70% (`P01`–`P22`), Val 15% (`P23`–`P27`), Teste Cego 15% (`P28`–`P32`).

## Metas de Avaliação e Bioestatística
- Métricas de detecção: mAP@50, F1-score, além de **Kappa de Cohen (κ)** e **MAE** em relação às contagens manuais do entomologista.
- Estatística fisiológica: ANOVA (DIC), Tukey HSD (`p < 0.05`) e regressão linear/não linear correlacionando densidade de pragas da IA com o decaimento de SPAD para estabelecer o Nível de Dano Econômico (NDE / LDE / EIL).
