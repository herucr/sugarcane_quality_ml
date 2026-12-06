# Sugarcane Brix classification — revision reproducibility candidate

**Revision release candidate (2.0.0-rc.1). Distribution of the audited candidate was confirmed by the corresponding author; final repository integration is subject to verification.** Historical baseline commit `9aca5851643eee7f865fe9a6a18fbb9cc9140e0d`. Historical E1/E3 correspond to manuscript historical E1/E2 respectively. The primary revision uses 1,863 records, 103 conservative identity groups, five repetitions of five outer folds and three inner folds. The ADD reference, P/M/F and 31 subset comparisons, conditional loss screens, seven full-feature model families, sensitivity analyses, A01 and CPU timing are separate from historical results. This is an empirical study, not an external validation or a new algorithm.

## Included scope
Five main tables, selected supplementary aggregate tables, four main figures, the sufficiency figure and exact figure-generation inputs. `code_review/` contains selected byte-identical implementation modules for inspection only: no locked protocol or complete runner is distributed in this candidate. It cannot perform full nested retraining. Exact protocol and checkpoint-linked A01 are retained separately pending permission. Historical per-group tables, original identifiers, data/lock/checkpoints/predictions, internal reviewer and author records are excluded. The scope is limited to the distributed aggregate artefacts and inspection-only code. The historical repository already contains row-level data; changing this candidate does not resolve historical public exposure.

## Aggregate verification (from repository root after authorized integration, or from candidate root locally)
```bash
python -m pip install -r revision/release/requirements-aggregate.txt
python revision/release/verify_aggregate.py
```
Regenerate quantitative figures on a disposable copy (the script writes a `figures/` directory alongside itself):
```bash
python revision/publication/supplement/figure_source/generate_figures.py
```
The script generates F1 incremental (main Fig. 2), F2 subsets (main Fig. 3), F3 sufficiency (SC1), F4 threshold errors (main Fig. 4). Graphviz workflow source is at `revision/publication/figure_source/Figure_1_workflow.dot`; run `dot -Tpdf <source> -o <new_output.pdf>` with Graphviz installed. Rendering bytes can vary by environment; preserved originals have fingerprints. No claim of complete numerical replay from raw data. The original 275 R01 and 100 A01 jobs remain in the local research archive; 704,214 archived prediction records are not bundled or independent observations. A01 requires 50 exact original baseline checkpoints. Original Windows environment and locked source bytes cannot be silently changed.

## Release conditions
The scoped `.gitattributes` preserves archived bytes under Git; do not normalize CSV line endings or alter historical root attributes. Generated copies are ignored. Use `python revision/release/verify_aggregate.py --strict` on the untouched staging candidate; ordinary verification permits only the eight expected regenerated figure files in the generator output directory. Do not use Python optimization (`-O`). The manifest checks integrity, not authenticity or permission.

Verify the candidate and historical baseline before integration. Software attribution and licensing are distinct from paper authorship and data permissions. Do not upload this candidate ZIP or internal archives wholesale. Do not edit historical root files until historical manifest compatibility is checked. No article DOI or acceptance claimed.

## Distribution and licensing
The candidate does not grant a new license over data or aggregate outputs. The existing historical MIT software license does not establish permission to distribute measurements, predictions, or revised code from all contributors. No additional data licence is granted by this distribution. Requests for restricted materials should be directed to the corresponding author, subject to the applicable permissions. Do not publish the internal archive or private access links.
