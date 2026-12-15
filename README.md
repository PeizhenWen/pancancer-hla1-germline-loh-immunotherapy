# Germline HLA Class I Divergence, Somatic HLA Loss, and Immune Checkpoint Blockade Benefit Across Solid Tumors: A Pretreatment Target-Trial Analysis

Statistical analysis pipeline, visualization scripts, and aggregate numeric summaries supporting the study above, constructed from publicly available data sources.

## Contents

### `code/`
- `code/stage1_fetch_additional_data.py`
- `code/stage1_run_models.py`
- `code/stage2_make_figures.py`
- `code/tnr_nogrid_mpl.py`

### `results/`
- `results/master_results.json`

### `environment/`
- Standard Python 3.10+ / R 4.x scientific computing stack

## Reproduction

1. Install the Python and/or R dependencies listed in `environment/`.
2. Retrieve the public source datasets using the acquisition scripts in `code/`.
3. Execute the analytical and statistical scripts in `code/` to regenerate `results/master_results.json` and derived summary tables.
4. Run the figure-generation script(s) in `code/` to reproduce the publication figures in `figures/`.
