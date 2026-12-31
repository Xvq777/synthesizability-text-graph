# Reproducibility code for "Screening inorganic crystals for synthesizability by integrating crystal text representations with crystal graphs"

> Prepared for submission to **ACS Journal of Chemical Information and Modeling (JCIM)**.
> Review-stage public repository for anonymous evaluation. Fill `[GitHub repository link]`,
> `[Zenodo dataset DOI]` and `[Zenodo code archive DOI]` in the manuscript Data and Software
> Availability Statement before submission. Author names and affiliations are withheld during
> peer review and will be added upon acceptance.

## Contents
- `scripts/` — original, unrenamed analysis and plotting scripts (`build_data.py`,
  `build_tables.py`, `draw_figures.py`, `build_disorder_figures.py`,
  `build_gnome_screening.py`, `build_workbook.mjs`, `verify_outputs.py`) and
  `style/` plotting helpers. Script names are kept identical to the manuscript
  workflow so relative imports and notebook cells continue to work.
- `configs/` — frozen computational settings for JCIM review:
  - `reproducibility_settings.json` — fixed split, bootstrap, thresholds, model provenance, evaluation settings;
  - `fusion_params.json` — frozen six-representation text fusion temperatures and coefficients;
  - `model_configs/` — 30 final training hyperparameter configurations (6 representations × 5 seeds) plus `jobs.json`;
  - `disorder_classifier_config.json` and `disorder_classifier_config_v2_sg.json` — disorder-classifier architecture configs.
- `env/requirements_training_lock.txt` — pinned training environment (79 packages).
- `demo/` — small, self-contained sample of the split, frozen coefficients and
  evaluation outputs (including a 6,000-row GNoME paired-score sample), plus `demo_check.py` for a smoke test.
- `requirements.txt` — pinned analysis Python dependencies; `LICENSE` — MIT.
- `CAPTIONS.md` — figure captions with `data/NN` cross references.

## Review-stage reproduction
1. `pip install -r requirements.txt`
2. `python demo/demo_check.py` (smoke test, no external data needed).
3. To regenerate every figure and table, obtain the aggregated dataset archive
   from `[Zenodo dataset DOI]` (or the review-stage public data release) and
   place `data/`, `tables/` and `SI/data/` at the same level as the scripts:
   ```
   reproduction_root/
     build_data.py  build_tables.py  draw_figures.py  build_disorder_figures.py
     style/  data/  tables/  SI/data/
   ```
   Then run:
   ```
   python build_data.py
   python build_tables.py
   python draw_figures.py
   python build_disorder_figures.py
   python verify_outputs.py
   ```
   FIG 5 / Table S14 additionally require the three GNoME prediction files named
   in `00_provenance/33_gnome_source_manifest.csv` (available from the original providers).

## Version pinning and licensing
- External database release versions/access dates: `[database versions and access dates]`.
- Source identifiers and CIF SHA-256 fingerprints of the 12,403 benchmark structures are in
  `01_split_indices/01_structures.csv` of the Zenodo dataset archive; upstream SHA-256 manifests
  are in `00_provenance/`.
- The MIT `LICENSE` applies to the original analysis/plotting scripts and configurations in this
  repository. Third-party pretrained models (Decider 4B, MatText BERT, CGCNN-based PU-learning
  classifier of Jang et al., JACS 2020, and the disorder classifier), external databases, and
  upstream code remain subject to their respective licenses and data-use policies and are not
  redistributed here.
- Machine-specific directories in `configs/model_configs/*.json` are replaced by
  `${PROJECT_ROOT}`; set this variable to your local project root when re-running training.

## Excluded by design
Raw CIF/structure libraries, precomputed crystal graphs, model checkpoints
(Decider 4B / MatText BERT / CGCNN / disorder classifier), BERT per-run raw
outputs and large log files are not stored in GitHub. See `04_Not_Public/`
in the accompanying Data Availability Statement package.
