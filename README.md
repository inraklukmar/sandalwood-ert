# Sandalwood ERT: synthetic-to-real heartwood estimation

Code for studies of ring-electrode electrical resistivity tomography (ERT) of Indian sandalwood (*Santalum album* L.). This is the single home for all code. Each paper is a tagged release.

## Releases and papers

| Release | Paper |
|---|---|
| v1.0.0 | Heliyon manuscript (U-Net vs classical inversion, harvested-log test) |
| v1.1.0 | EAAI manuscript "Synthetic-to-Real Transfer in Resistivity Tomography of Sandalwood" (adds Blocks B to D) |

## Contents

- `synthetic_benchmark/` - finite-element forward model (12-electrode closed ring, 108 dipole-dipole quadrupoles, pyGIMLi), sandalwood-calibrated generator, U-Net and no-skip ablation, classical ring-LM inversion, `blockB*` (direct regression, noise and faults, training size, seeds), `blockC*` (features and XGBoost, eccentric heartwood, shift, randomized inputs) and `blockD*` (statistics, SHAP, bottleneck, realism, localization, direction). `RUN_ORDER_blockD.txt` gives the run order. Trained weights of the main models are included.
- `real_log_analysis/` - extraction rule and statistics for the 48 destructively validated logs. Scripts only.
- `figures/` - figure scripts.

## Data

The real-log data (ERT scans, per-log measurements, locations) are **not included** and must never be added. *Santalum album* is a protected species and the records are subject to disclosure restrictions. Access may be considered on reasonable request to the corresponding author (gauri.kalnoor@manipal.edu). All synthetic data can be regenerated with the scripts; seeds are fixed. The real-log scripts need the withheld inputs to run.

## Usage

    pip install -r requirements.txt
    bash synthetic_benchmark/pipeline_sw.sh
    cd synthetic_benchmark && python eval_sw.py

Tested with Python 3.12, PyTorch 2.14, pyGIMLi 1.6.1. Block D also needs shap, xgboost and lightgbm.

## Citation

See `CITATION.cff`. Cite the Zenodo DOI (all versions) given in the release notes, and the paper.

## License

MIT (see `LICENSE`).
