# Reproducibility code for "Screening inorganic crystals for synthesizability by integrating crystal text representations with crystal graphs"

## Contents
- `scripts/` — original, unrenamed analysis and plotting scripts (`build_data.py`,
  `build_tables.py`, `draw_figures.py`, `build_disorder_figures.py`,
  `build_gnome_screening.py`, `build_workbook.mjs`, `verify_outputs.py`) and
  `style/` plotting helpers. Script names are kept identical to the manuscript
  workflow so relative imports and notebook cells continue to work.
- `configs/` — frozen computational settings:
  - `reproducibility_settings.json` — fixed split, bootstrap, thresholds, model provenance, and evaluation settings;
  - `fusion_params.json` — frozen six-representation text fusion temperatures and coefficients;
  - `model_configs/` — 30 final training hyperparameter configurations (6 representations × 5 seeds) plus `jobs.json`;
  - `disorder_classifier_config.json` and `disorder_classifier_config_v2_sg.json` — disorder-classifier architecture configs.
- `env/requirements_training_lock.txt` — pinned training environment (79 packages).
- `demo/` — small, self-contained sample of the split, frozen coefficients, and
  evaluation outputs (including a 6,000-row GNoME paired-score sample), plus
  `demo_check.py` for a smoke test.
- `requirements.txt` — pinned analysis Python dependencies; `LICENSE` — MIT.
- `CAPTIONS.md` — figure captions with `data/NN` cross references.

## Reproduction
1. `pip install -r requirements.txt`
2. `python demo/demo_check.py` (smoke test, no external data needed).
3. Place the archived aggregated data directories `data/`, `tables/`, and
   `SI/data/` inside `scripts/`, alongside the scripts and `style/`:
   ```
   reproduction_root/
     scripts/
       build_data.py  build_tables.py  draw_figures.py  build_disorder_figures.py
       build_gnome_screening.py  build_workbook.mjs  verify_outputs.py
       style/
       data/
       tables/
       SI/data/
   ```
   Then, from `reproduction_root/`, run:
   ```
   python scripts/build_data.py
   python scripts/build_tables.py
   python scripts/draw_figures.py
   python scripts/build_disorder_figures.py
   python scripts/verify_outputs.py
   ```
   The GNoME screening figure (Fig. 5) and Table S14 additionally require the
   three upstream GNoME prediction files listed in
   `00_provenance/33_gnome_source_manifest.csv`, which must be obtained from
   the original providers.

## Version pinning and licensing
- Source identifiers and CIF SHA-256 fingerprints of the 12,403 benchmark
  structures are in `01_split_indices/01_structures.csv` of the archived
  dataset; upstream SHA-256 manifests are in `00_provenance/`. Frozen split,
  bootstrap, threshold, and model settings are in
  `configs/reproducibility_settings.json`.
- The MIT `LICENSE` applies to the original analysis/plotting scripts and
  configurations in this repository. Third-party pretrained models (Decider 4B,
  MatText BERT, the CGCNN-based PU-learning classifier of Jang et al., JACS
  2020, and the disorder classifier), external databases, and upstream code
  remain subject to their respective licenses and data-use policies and are not
  redistributed here.
- Machine-specific directories in `configs/model_configs/*.json` are replaced
  by `${PROJECT_ROOT}`; set this variable to your local project root when
  re-running training.

## Excluded by design
Raw CIF/structure libraries, precomputed crystal graphs, model checkpoints
(Decider 4B / MatText BERT / CGCNN / disorder classifier), BERT per-run raw
outputs, and large log files are not stored in GitHub. They are documented in
the accompanying Data Availability Statement package.
