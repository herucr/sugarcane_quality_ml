# Sugarcane Brix classification — reproducibility repository

This repository preserves the historical fixed-split experiments and adds a revision-stage aggregate reproducibility package for the manuscript *Predictive value and limits of internode position for sugarcane Brix classification under stalk-aware validation*. The revised manuscript is under review; no acceptance or article DOI is claimed.

## Revised study (release candidate 2.0.0-rc.1)

See [revision/README.md](revision/README.md). The revision uses 1,863 retained internode observations in 103 conservative identity groups, five repetitions of nested five-fold group-disjoint evaluation, three inner folds, seven full-predictor classifiers and an additive logistic reference model. It examines predictive information, conditional sufficiency, robustness and error profiles, rather than proposing a new learning algorithm. The distributed package contains five main tables, 31 supplementary tables, publication figures, plotting inputs and selected inspection-only source modules. It supports aggregate verification and figure regeneration, **not standalone retraining or full checkpoint replay**. Restricted measurements, group manifests and revision prediction/checkpoint archives are not included in the new directory. The existing historical tree includes row-level artefacts; it is not a data-free repository.

```bash
python -m pip install -r revision/release/requirements-aggregate.txt
python revision/release/verify_aggregate.py --strict
```

See the revision README for plotting instructions and limits. Use a separate environment from the historical experiments.

## Historical study (1.1.0)

Historical source and outputs are preserved at commit [`9aca585`](https://github.com/herucr/sugarcane_quality_ml/tree/9aca5851643eee7f865fe9a6a18fbb9cc9140e0d). See the [original README](https://github.com/herucr/sugarcane_quality_ml/blob/9aca5851643eee7f865fe9a6a18fbb9cc9140e0d/README.md) for its exact training and figure-generation instructions. The historical root folders `data/`, `configs/`, `src/`, `results/`, `figures/` and `docs/` are retained unchanged. Historical repository E1 and E3 correspond to manuscript historical E1 and E2, respectively (15 °Bx); repository E2 and E4 are 16 °Bx sensitivity scenarios. Do not mix historical and revision results or environments.

## Integrity and rights

The root `MANIFEST.sha256` indexes all tracked release files except itself. The historical manifest is preserved in the pinned historical commit. The revision has its own strict manifest. The existing MIT software licence is retained; this is not a blanket licence for research data or a new licensing grant for restricted artefacts. The corresponding author confirmed distribution of the audited candidate. Requests for restricted data and complete revision archives remain subject to applicable permissions. Software citation metadata retains the historical attribution pending any contributor-authorized updates; it does not determine the article author order. No internal author records or reviewer correspondence are distributed.
