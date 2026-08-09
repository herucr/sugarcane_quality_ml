# Sugarcane quality classification: reproducible experiments

This repository contains the complete reproducibility package: input data,
quality-control outputs, frozen splits, every Python program used in the final
workflow, selected configurations, test predictions, statistical analyses,
runtime benchmarks, Excel workbooks, and publication figures for a comparison
of seven classifiers on tabular sugarcane quality data.

The compared models are Logistic Regression, KNN, SVM, Random Forest, MLP,
Deep & Cross Network (DCN), and TabNet. Balanced accuracy is the primary metric.

## Experimental scenarios

| Scenario | Target | Split unit |
|---|---|---|
| E1 | Brix >= 15 | Internode-level stratified split |
| E2 | Brix >= 16 | Internode-level stratified split (sensitivity) |
| E3 | Brix >= 15 | Stalk-disjoint grouped split |
| E4 | Brix >= 16 | Stalk-disjoint grouped split (sensitivity) |

All scenarios use a frozen train/validation/test allocation of approximately
72%/18%/10% with split seed 42. Deep models use ten prespecified seeds:
`11, 22, 33, 42, 55, 66, 77, 88, 99, 111`. Random Forest uses seeds 0-9.

## Repository layout

```text
data/               raw data, processed data, frozen split, and documentation
configs/            selected configurations for all seven models
src/                preprocessing, training, analysis, and figure programs
results/            frozen CSV/JSON outputs and six audit-ready Excel workbooks
figures/            primary and supplementary PNG, PDF, and SVG figures
docs/               methods, output catalogue, figure guide, and release notes
```

The original source dataset contained 1,889 rows. After quality-control filtering, the analytical dataset used in this study contains 1,863 rows.
after applying the prespecified QC ranges documented in `data/QC_RULES.csv`.
No suspect measurement was imputed or manually guessed. `Kelas_Lama` is retained
only for provenance; the experiments use labels derived directly from Brix.

## Quick start

Python 3.11 is recommended. Create an isolated environment and install:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Verify preprocessing and the frozen split without training models:

```bash
python src/prepare_data.py
python src/create_splits.py
python src/verify_repository.py
```

Reproduce the trained-model outputs:

```bash
python src/run_conventional_models.py
python src/run_mlp.py
python src/run_dcn.py
python src/run_tabnet.py
```

These programs perform the frozen grid search on validation data and final
multi-seed evaluation. They may take substantial time, particularly DCN and
TabNet. Generated files are written below `results/generated/` and do not
overwrite the archived results used by the manuscript.

Reproduce runtime and statistical analyses:

```bash
python src/benchmark_runtime.py
python src/analyze_statistics.py
python src/analyze_sensitivity.py
```

Regenerate all archived supplementary figures from frozen predictions and summaries:

```bash
python src/figures/generate_all_figures.py
```

Regenerate the three primary figures focused on E1 and E3:

```bash
python src/figures/generate_primary_figures.py
```

Regenerate the existing training-history plots without retraining:

```bash
python src/figures/generate_loss_curves.py --plot-only \
  --history results/training_history/loss_history_seed42.csv
```

The MLP panel shows training loss and validation score because scikit-learn's
`MLPClassifier` does not expose epoch-level validation loss. DCN and TabNet show
training and validation loss. Training-history plots are descriptive seed-42
reruns and do not replace the frozen ten-seed test results.

## Statistical interpretation

Ten seeds quantify algorithmic stability, not ten independent datasets.
Paired comparisons therefore average correctness across seeds within each
model/sample, bootstrap at the stalk level, use cluster sign-flip tests, and
apply Holm correction within each scenario. E1 and E3 are the primary 15 °Bx
analyses. E2 and E4 are secondary 16 °Bx threshold-sensitivity analyses.
Differences between scenarios should not be interpreted as isolated causal
effects of the threshold or splitting strategy.

## Workbooks and output catalogue

The `results/workbooks/` directory contains the complete Excel outputs from
data audit through supplementary tables. `docs/OUTPUT_CATALOG.md` maps each
input, program, output, and figure to its role in the workflow.

## Manuscript exclusion

The integrated manuscript and internal Results/Discussion drafts are
intentionally excluded from this release. They remain under team review and
are not required to reproduce the computational results.

## Main reproducibility notes

- Hyperparameters and probability cutoffs are selected on validation data.
- Test data are used only for final evaluation and figure generation.
- Standardization is fitted on training data only.
- For representative figures, deep models use seed 42, Random Forest uses seed
  0, and deterministic models use their sole run.
- The repository includes exact sample-level test probabilities so ROC, PR, and
  confusion-matrix figures can be regenerated without retraining.

## Citation and license

Update the placeholder repository URL and article details in `CITATION.cff`
before public release. Source code is provided under the MIT License. The data
are included in this team-ready package for reproducibility, but the repository
must remain private until all data owners confirm the public data licence.
