# Imbalance handling strategies in ClinicalBERT for heart failure triage (MIMIC-IV-ED)

Analysis code for the manuscript *"Comparative Analysis of Data Imbalance Handling Strategies in ClinicalBERT for Heart Failure Patient Triage in MIMIC-IV-ED"*.

**No data are included.** MIMIC-IV and MIMIC-IV-ED are available only to credentialed users through PhysioNet under a data use agreement. All notebooks are provided without outputs.

## Data access
1. Complete PhysioNet credentialing and sign the data use agreements for MIMIC-IV v3.1 and MIMIC-IV-ED v2.2.
2. Provide these tables as CSV files: `hosp/patients`, `hosp/diagnoses_icd`, `ed/edstays`, `ed/triage` (and, only for the timing analysis in notebook 23, `ed/vitalsign`).

## Environment
All experiments ran in Kaggle notebooks (NVIDIA Tesla T4, 16 GB) with Python 3.13, PyTorch 2.11, Transformers 5.20, scikit-learn 1.6.1, imbalanced-learn 0.14.2, LightGBM 4.6.0, NumPy 2.1.3, and pandas 2.3.3, using the `emilyalsentzer/Bio_ClinicalBERT` checkpoint. See `requirements.txt`.

## How the notebooks fit together
Every notebook starts with a header cell (in Indonesian, like the code comments) that lists its title, the manuscript section it supports, the accelerator, the **inputs** (outputs of earlier notebooks to attach on Kaggle via *Add Input → Your Work → Notebook output*), and the **outputs** it writes to `/kaggle/working`. Notebooks find their inputs anywhere under `/kaggle/input/**`. Outputs marked *"per kunjungan, jangan dibagikan"* contain visit-level data and must not be shared.

On Kaggle, the data-preparation notebooks `00`, `00b`, `00c`, and `10` kept their file names, and all other notebooks were saved with the prefix `K3_` (three-class run), for example `K3_20d_tahap2_S4` for `20d_tahap2_S4.ipynb`. Each header states the Kaggle name.

## Pipeline

| Step | Notebooks | Purpose | Manuscript |
|---|---|---|---|
| 0 | `0_cohort/00a` | Adult ED visits followed by an admission with ICD-9 428* / ICD-10 I50* (any position) | 3.1 |
| 1 | `1_data_preparation/00`, `00b` | Cleaning, patient-grouped stratified split (`StratifiedGroupKFold`, seed 42), frozen [CLS] embeddings; `00b` merges ESI 4–5 into ESI 3 without re-splitting | 3.1, 3.3 |
| | `00c` | Alternative frozen representations | 3.7 |
| | `10` | Cleaning of triage vital signs | 3.1, 3.8 |
| | `20a` | Non-cohort adult ED visits for stage 1 (cohort patients removed) | 3.9 |
| 2 | `2_main_experiment/01`–`04` | S1 cross-entropy, S2 SMOTE, S3 weighted CE, S4 class-weighted focal loss on frozen [CLS] | 4.1 |
| | `05` | Statistics (cluster bootstrap) | 4.1 |
| | `05b` | Grid-search plots | 3.5 |
| | `06` | Integrated Gradients on the frozen text model (thesis only; not in the manuscript) | – |
| 3 | `3_text_robustness/07a`–`07d` | TF-IDF features | 4.3 |
| | `08` | Threshold (logit-bias) adjustment on out-of-fold predictions | 4.2 |
| | `09`, `09c` | Fine-tuning of text-only models (`09c` is the CV-tuned version used in the manuscript) | 4.3, 4.5 |
| | `12` | Thesis robustness summary (uses `09`/`09b`; the fine-tuning rows of Table 2 come from `09c`) | – |
| | `13` | AUROC/AP for ESI 1, four-class analysis, missingness by ESI level | 4.2, 4.3, 4.4 |
| | `14`, `15` | Alternative representations, ensemble | 4.3 |
| 4 | `4_frozen_vital_signs/11a`–`11l`, `11z` | Frozen [CLS] + vital signs (with / without missingness indicators, with clinical features) | 4.3, 4.4 |
| | `16` | Missingness by subgroup for frozen vital-sign models | 4.4 |
| 5 | `5_finetuned_vitals_as_text/16b` | Missingness by subgroup for fine-tuned vital-sign models | 4.4 |
| | `19a`, `19b` | Vital signs as text with median imputation (missingness shortcut; excluded) | 4.4 |
| | `19c`, `19d` | Vital signs as text with random hot-deck imputation | 4.5 |
| | `20b` | Stage 1 on non-cohort ED visits | 3.9 |
| | `20c`, `20d` | Stage 2 on the cohort; `20d` (S4) is the final model | 4.5, 4.6 |
| 6 | `6_final_model/18` | Thesis version of model selection, which used a test-set rule; **not** used in the manuscript | – |
| 7 | `7_revision_analyses/21` | Calibration, imputation-draw sensitivity, Integrated Gradients of the final model | 4.6, 4.7 |
| | `22` | Missingness-shortcut check on out-of-fold training predictions (training-data selection) | 3.6, 3.8 |
| | `23` | Label-level shortcut checks, masking test, rule-only baseline, timing | 4.4, 4.7 |
| | `24` | Frozen candidates on the three common folds and selection rule applied on training data | 3.6 |
| | `25` | LightGBM structured-data baseline | 3.7, 4.6 (Table 5) |
| 8 | `8_figures/26` | Figures 2–5 and the CV–test agreement (Spearman ρ, MAD) from aggregate CSVs | 4.2–4.6 |

**Four-class sensitivity analysis (Section 4.3):** run `01`–`04` and `13` on the output of `00` instead of `00b` (Kaggle names without the `K3_` prefix); the number of classes is read from `prep_config.json`.

Model selection in the manuscript uses training data only (notebooks `22` and `24`) and selected the two-stage model with class-weighted focal loss (S4). Notebook `18` documents the earlier thesis procedure, which used the test set and picked the same two-stage model with weighted cross-entropy (S3); the manuscript reports the two as comparable.

## Notebooks not included
- `10b` and `17a`–`17z`: an exploratory multimodal experiment that added demographics (age, sex, arrival mode). It was not used in the manuscript or for the final model. Notebooks `11e`–`11l` and `24` keep a `DEMOGRAFI` switch for it, which is set to `False`, and notebook `18` lists it only as an optional candidate.
- `09b`: a thesis rerun of `09` with a longer epoch range, superseded by `09c`. Notebook `12` uses it only if it is attached.

## Privacy
Outputs used in the manuscript contain only aggregate metrics. Do not commit any MIMIC-derived row-level files (CSV, NPZ/NPY, model weights) to a public repository.
