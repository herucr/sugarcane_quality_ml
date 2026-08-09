# Input, program, and output catalogue

## Inputs and frozen design

| Location | Contents |
|---|---|
| `data/raw/sugarcane_raw.xlsx` | Original source workbook |
| `data/raw/sugarcane_raw.csv` | CSV representation of the raw input, 1,889 observations |
| `data/processed/sugarcane_clean.csv` | QC-passed analytical data, 1,863 observations |
| `data/processed/excluded_by_qc.csv` | The 26 excluded observations and QC provenance |
| `data/QC_RULES.csv` | Prespecified operational QC ranges |
| `data/splits/split_manifest.csv` | Frozen E1–E4 train/validation/test assignments |
| `configs/*.csv` | Selected hyperparameters and probability cutoffs |

## Python programs

| Program | Role | Principal archived output |
|---|---|---|
| `src/prepare_data.py` | Apply QC and derive labels | `data/processed/` |
| `src/create_splits.py` | Create frozen internode/stalk splits | `data/splits/split_manifest.csv` |
| `src/run_conventional_models.py` | LR, KNN, SVM, RF tuning and evaluation | `results/metrics/`, `results/predictions/` |
| `src/run_mlp.py` | MLP tuning and evaluation | metrics, predictions, configuration |
| `src/run_dcn.py` | DCN tuning and evaluation | metrics, predictions, configuration |
| `src/run_tabnet.py` | TabNet tuning and evaluation | metrics, predictions, configuration |
| `src/benchmark_runtime.py` | Common runtime benchmark | `results/runtime/` |
| `src/analyze_statistics.py` | Cluster-aware statistical comparisons | `results/statistics/` |
| `src/analyze_sensitivity.py` | Threshold/split sensitivity summaries | `results/statistics/` |
| `src/figures/generate_primary_figures.py` | Primary E1/E3 Figures 1–3 | `figures/primary/` |
| `src/figures/generate_all_figures.py` | Supplementary figure suite | `figures/` |
| `src/figures/generate_loss_curves.py` | Descriptive training histories | loss-curve figures |
| `src/verify_repository.py` | Data/split integrity checks | PASS/FAIL terminal report |

Supporting modules are `src/common_experiment.py`, `src/figures/common.py`, and
the individual ROC, PR, confusion-matrix, comparison, and trade-off generators.

## Excel outputs

| Workbook | Scope |
|---|---|
| `Audit_dan_Dataset_Induk_Final_Tebu.xlsx` | Data audit, QC, exclusions, clean dataset |
| `Protokol_Eksperimen_Tebu_v1.0.xlsx` | Frozen experimental protocol |
| `Hasil_Tahap_3_Model_Konvensional_Tebu.xlsx` | Conventional-model outputs |
| `Hasil_Final_Tahap_4_Perbandingan_7_Model.xlsx` | Final seven-model comparison |
| `Hasil_Tahap_7_Analisis_Statistik_dan_Pemilihan_Model.xlsx` | Statistical analysis and model selection |
| `Supplementary_Tables_S1-S12.xlsx` | Final supplementary tables |

All six workbooks are stored under `results/workbooks/`.

## Figures

- `figures/primary/`: final manuscript Figures 1–3, focused on E1 and E3.
- `figures/`: archived supplementary performance, ROC, PR, confusion-matrix,
  runtime trade-off, and E1–E4 loss figures.
- Every publication figure is supplied as PNG, PDF, and SVG where applicable.

## Deliberately excluded

- Integrated manuscript.
- Internal Results/Discussion draft.
- Revision-stage narrative documents.
- Inspection dumps, previews, caches, and temporary notebook conversions.
