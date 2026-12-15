# Calibration of Tumor Mutational Burden Across Targeted Sequencing Panels, Germline Filters, and Genetic Ancestries

Reproducible statistical code, plotting routines, and frozen aggregate summary tables for the study above, based solely on open-access public datasets.

## Contents

### `code/`
- `code/msk_reporting.py`
- `code/stage1a_download_core.py`
- `code/stage1b_download_mafs.py`
- `code/stage1c_gnomad_full_panels.py`
- `code/stage1c_gnomad_pass_clean.py`
- `code/stage1c_gnomad_vcf_tabix.py`
- `code/stage1d_tcga_wes_4panel_downsample.py`
- `code/stage2a_ici_and_msi.py`
- `code/stage2b_origimed_eas7_oncokb.py`
- `code/stage2c_parse_tcga_mc3.py`
- `code/stage2d_master_calibration_engine.py`
- `code/stage3a_generate_figures.py`
- `code/tnr_nogrid_mpl.py`

### `results/`
- `results/eas7_sample_tmb_oncokb.tsv`
- `results/master_results.json`
- `results/msk50k_sample_tmb_oncokb.tsv`
- `results/origimed_sample_tmb_oncokb.tsv`
- `results/stage2a_ici_msi_results.json`
- `results/stage2b_origimed_eas7_oncokb_results.json`
- `results/tcga_mc3_4panel_counts.tsv`

### `environment/`
- `environment/raw_data_sha256.json`
- `environment/python_requirements.lock`
- `environment/r_session_info.txt`

## Reproduction

1. Install the Python and/or R dependencies listed in `environment/`.
2. Retrieve the public source datasets using the acquisition scripts in `code/`.
3. Execute the analytical and statistical scripts in `code/` to regenerate `results/master_results.json` and derived summary tables.
4. Run the figure-generation script(s) in `code/` to reproduce the publication figures in `figures/`.
