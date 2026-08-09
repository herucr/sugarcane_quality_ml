# Computational methodology

## Study design

The analytical unit is an internode nested within a sugarcane stalk. The raw
input contains 1,889 observations. Prespecified operational quality-control
rules exclude 26 observations, leaving 1,863 observations from 104 stalks.

Five morphometric predictors are used: `Jarak`, `Panjang`, `Drata`, `Keliling`,
and `Berat`. Targets are derived directly from measured Brix. The primary
threshold is 15 °Bx (E1 and E3); 16 °Bx (E2 and E4) is a sensitivity analysis.

## Frozen scenarios

- E1: 15 °Bx, internode-level stratified split.
- E2: 16 °Bx, internode-level stratified split; sensitivity analysis.
- E3: 15 °Bx, stalk-disjoint grouped split.
- E4: 16 °Bx, stalk-disjoint grouped split; sensitivity analysis.

Each scenario uses a frozen train/validation/test allocation generated with
split seed 42. Preprocessing is learned from training data only. Hyperparameters
and probability cutoffs are selected on validation data. Test sets are reserved
for final evaluation.

## Models and repeated runs

The seven models are Logistic Regression, KNN, SVM, Random Forest, MLP, DCN,
and TabNet. Deep models use seeds 11, 22, 33, 42, 55, 66, 77, 88, 99, and 111;
Random Forest uses seeds 0 through 9. Deterministic models have one frozen run.
Selected grids and cutoffs are archived under `configs/`.

## Evaluation

Balanced accuracy is the primary metric. Secondary metrics include accuracy,
precision, recall, specificity, F1, ROC AUC, and PR AUC. The repository also
archives test probabilities, runtime benchmarks, algorithmic stability,
cluster-bootstrap summaries, cluster sign-flip comparisons, Holm-adjusted
results, and performance-efficiency summaries.

Ten model seeds represent algorithmic variability conditional on one frozen
split; they are not independent biological replications. Comparisons therefore
aggregate correctness within model/sample and account for clustering by stalk.

## Reproducibility boundary

The archived CSV, JSON, Excel, and figure files are frozen outputs used for
audit. Rerun scripts write to generated-output locations and should not replace
the archived evidence unless a new release is intentionally created.

The exact physical definition and unit of `Berat` must be confirmed from the
original measurement protocol before the data dictionary is considered final.
