# IBL null-model benchmark

Code and result files for the manuscript *"Null models must match the temporal structure of the decoded variable: fold-induced inflation and false positives in brain-wide neural decoding"* (Mittal, Kaur and [Supervisor], Thapar Institute of Engineering and Technology).

The study decodes the block prior from pre-stimulus spiking activity in the International Brain Laboratory (IBL) brain-wide map, and compares two cross-validation fold schemes (time-respecting and interleaved) with three null models (naive permutation, circular shift and pseudosessions).

## Data

All neural data are public and are downloaded on demand from IBL's server (`openalyx.internationalbrainlab.org`) with the ONE-api. No data are stored in this repository except the analysis results in `results/`. The ONE password in the scripts (`international`) is IBL's published public-access password.

## Environments

Two Python environments were used:

| Environment | Used for | Package list |
|---|---|---|
| `ibl_env` | main analysis, positive control, figures | `ibl_env_requirements.txt` (scikit-learn 1.9.0) |
| `prior_env` (Python 3.10) | IBL's released pipeline only | `prior_env_requirements.txt` (scikit-learn 1.7.2) |

Create an environment and install its packages with `pip install -r <requirements file>`. The IBL pipeline additionally requires the `int-brain-lab/prior-localization` repository at commit `380e7e6`, installed into `prior_env`.

The scripts were run on Windows and contain absolute paths (`E:/IBL_PROJECT/...`, `C:/IBL_PROJECT/...`) near the top of each file. Change these to your own folders before running.

## Files and order of use

| Step | File | What it does | Output |
|---|---|---|---|
| — | `benchmark_insertion_list.csv` | List of probe insertions analysed | — |
| 1 | `run_per_region.py` | Main analysis: 170 region-sessions × 2 fold schemes × 3 null models × 1,000 surrogates | `results/results_region_v2.csv` |
| 2 | `positive_control_region.py` | Decodes signed stimulus contrast in the same region-sessions (naive permutation, 1,000 surrogates) | `results/positive_control_region.csv` |
| 3 | `run_foldswap.py` | Runs IBL's released pipeline with `shuffle = True` and `shuffle = False` (run each condition separately, in `prior_env`) | per-session output folders |
| 4 | `parse_foldswap.py` | Collects the IBL-pipeline output into one table | `results/foldswap_regions.csv` |
| 5 | `make_figures.py` | Draws the manuscript figures from the result files | `figures/` |

Random seeds: 20261015 (surrogate generation), 42 (interleaved fold assignment), 7 (cluster bootstrap).

## Figures

`python make_figures.py` writes four figures. Their file names do not follow the manuscript order:

| File | Manuscript |
|---|---|
| `fig2_inflation` | Fig. 1 |
| `fig1_detection_rates` | Fig. 2 |
| `fig3_mechanism` | Fig. 3 |
| `fig4_control` | Fig. 4 |

## Licence

MIT (see `LICENSE`).
