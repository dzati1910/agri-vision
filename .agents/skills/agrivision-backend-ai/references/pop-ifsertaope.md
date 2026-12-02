# IFSertãoPE Approved Research Protocol Reference (Edital SUAP nº 3268/2026)

- **Institution:** IFSertãoPE – Campus Petrolina Zona Rural (CPZR), Labs: Proteção de Plantas & IFEduca4.0.
- **Supervisor:** Prof. Daniel Amaral | **Term:** 2026-09-01 to 2027-08-31.
- **Target:** *Planococcus citri* (Risso) on *Vitis vinifera* (BRS Vitória / Itália); prevents sap loss, honeydew *fumagina* (*Capnodium* sp.), and GLD virus vectoring.

## POP Summary
- **POP 01 (Stock Colony):** *Cucumis maximo* cv. 'Jacarezinho' pumpkins disinfected in 0.25% sodium hypochlorite (20 min), solid vaseline escape barrier renewed every 3 days, inoculated with 15–20 adult females via #0 brush, ~28-day cycle at 25 ± 2 °C, 70 ± 10% RH, 12h photoperiod.
- **POP 02 (DIC Experimental Design & SPAD-502):**
  - 4 treatments (`T0`: 0 insects control; `T1`: 5–10 nymphs; `T2`: 20–30 individuals; `T3`: >50 individuals/colony), min 8 potted plants per treatment (`P01`–`P32`).
  - Weekly evaluations on `D0, D7, D14, D21, D28` DPI; SPAD-502 measured at 3–5 points per marked leaf mid-third (avoiding thick primary veins), recording mean & std dev.
- **POP 03 (Galaxy S25 Camera Protocol):**
  - Disable Samsung *Scene Optimizer* (prevents smoothing white nymph wax); use native **4:3** aspect ratio (no 16:9 crop).
  - **Modality A (Macro):** 3x telephoto lens at 15–25 cm (avoids phone shadow); 10 mm metric scale card on first 5 photos/day.
  - **Modality B (Field Overview):** 30–50 cm whole leaf/context at 0°, 30°, 45° angles.
  - Mandatory lab filename mask: `P[PlantaID]_D[DiaPosInfestacao]_T[Tratamento]_[MODALIDADE]_[NumSequencial].jpg` (e.g., `P08_D14_T2_MACRO_003.jpg`).
- **POP 04 (5-Class CVAT Taxonomy & Anti-Leakage Split):**
  - `0`: `Pcitri_adulto` (2–4 mm oval, 18 pairs waxy lateral filaments)
  - `1`: `Pcitri_ninfa` (< 1.5 mm, mobile/settled, yellowish-white, incipient wax)
  - `2`: `Pcitri_colonia` (dense clusters & ovisac egg masses with indistinguishable individuals)
  - `3`: `sintoma_fumagina` (black/dark sooty mold layer on leaf blade)
  - `4`: `sintoma_clorose` (yellow/depigmented chlorotic patches near feeding sites)
  - **Gold Standard Split (GroupKFold by `plant_id`):** Train 70% (`P01`–`P22`), Val 15% (`P23`–`P27`), Blind Test 15% (`P28`–`P32`).

## Evaluation & Biostatistics Targets
- Detection metrics: mAP@50, F1-score, plus **Cohen's Kappa (κ)** and **MAE** against entomologist manual counts.
- Physiological statistics: ANOVA (DIC), Tukey HSD (`p < 0.05`), and linear/non-linear regression correlating AI pest density with SPAD decay to establish Economic Injury Level (LDE/EIL).
