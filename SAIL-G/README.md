# SAIL-G: Closed-form Gaussian replay for updating brain-network diagnosis across hospitals without storing patient connectomes

Code for the article *"SAIL-G: Closed-form Gaussian replay for updating brain-network diagnosis across hospitals without storing patient connectomes"*
(Fadwa Messaoudi, Rebh Soltani, Hela Ltifi — University of Kairouan).

SAIL-G learns hospitals one after another. Instead of storing patients, it keeps one closed-form, low-rank
Gaussian per site and class, and replays labelled synthetic connectomes through a GCN with teacher distillation.

> **No data are included.** REST-meta-MDD, ABIDE-I (Preprocessed Connectomes Project) and SRPBS must be obtained
> from their consortia under their data-use agreements.

## Repository layout

```
SAIL-G/
├── sailg/       pipeline (python -m sailg)
├── configs/     exact command lines of each campaign of the paper
├── scripts/     data preparation, membership-inference audit, privacy screening, result figures
├── tests/       pytest smoke tests
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Installation

```bash
git clone https://github.com/messaoudifadwa67-a11y/SAIL-G.git
cd SAIL-G/SAIL-G
pip install -r requirements.txt
python -m sailg --help
```

A GPU is recommended for the full campaigns. On Colab, data and results live in Google Drive
(`/content/drive/MyDrive`). Elsewhere, set `export SAILG_ROOT=/path/to/data_and_results`.

## Quick check (no real data)

```bash
python -m sailg --synthetic --selftest --atlas_check off --out runs_selftest   # 23 protocol tests
pytest tests/
```

## Data layout (under `SAILG_ROOT`)

| Folder | Content | Produced by |
|---|---|---|
| `REST-META-MDD/` | DPABI ROI time series (`ROISignals_*.mat`) and phenotype file | consortium |
| `ABIDE_pcp_aal/` | PCP C-PAC AAL time series + `Phenotypic_ABIDE_pcp.csv` | `scripts/prepare_abide.py` |
| `SRPBS_MDD/` | SRPBS site folders with precomputed BAL-140 FC | consortium |
| `SRPBS_MDD_cache/` | `srpbs_mdd_bal140.npz`, `subjects.csv`, `manifest.json` | `scripts/prepare_srpbs.py` |

## Reproducing the paper

Each step resumes automatically after an interruption.

```bash
bash configs/restmdd.sh main            # selection + 5 seeds × 5 orders, ensemble of 3
bash configs/restmdd.sh complement      # DER++ / EWC on extended grids
bash configs/restmdd.sh complement_ewc
bash configs/restmdd.sh ablations
bash configs/restmdd.sh ablations2
bash configs/restmdd.sh forge           # FORGE under its own protocol
python scripts/prepare_abide.py && bash configs/abide.sh main
python scripts/srpbs_inventory.py && python scripts/prepare_srpbs.py && bash configs/srpbs.sh
bash configs/privacy.sh                 # membership inference + privacy screening (no training)
python scripts/make_result_figures.py
```

| Article item | Command | Output file |
|---|---|---|
| Table 4, Tables S2–S3 | `restmdd.sh main` | `SAIL_runs_v62/summary.md`, `per_holdout_site.csv` |
| Table 5, Table S7 (ABIDE-I, SRPBS) | `abide.sh main`, `srpbs.sh` | `SAIL_runs_abide_v63_final/`, `SAIL_runs_srpbs_v63_final/` |
| Table 6 (forgetting) | the three main campaigns | `FOR` column of each `summary.md` |
| Table 7 (FORGE) | `restmdd.sh forge` | `SAIL_runs_v63_forge/summary.md` |
| Table 9, Table S4 (ablations) | `restmdd.sh ablations`, `ablations2` | `SAIL_runs_v62/summary.md`, `tests.csv` |
| Table 10 (membership inference) | `scripts/membership_inference.py --dataset …` | `SAIL_MIA/<dataset>/mia_resume.csv` |
| Table S5, Fig. 8 (privacy screening) | `scripts/privacy_screening.py`, `scripts/fig_privacy_tradeoff.py` | `SAIL_MIA/criblage_restmdd/criblage_resume.csv` |
| Section 4.2 (generator quality, memory) | main campaigns | `GEN_*`, `MEM_BYTES` columns of `runs.csv`, `memory_per_step.csv` |
| Figs. 3, 4, S1, S2 | `scripts/make_result_figures.py` | `figures_EN/` in each results folder |

## Validity safeguards built into the code

* **Inductive prediction**: every subject is predicted alone; a batch-invariance test runs in every campaign.
* **No leakage**: a data-flow audit stops the run if any test or external subject is read outside evaluation code.
* **Pre-registered splits**: learned and external sites are fixed by a rule before any result; hyperparameters
  are selected on validation with dedicated seeds, then frozen for ABIDE-I and SRPBS.
* **23 automatic tests** before each campaign, including mutation tests.
* **Statistics**: hierarchical bootstrap (seeds, then orders), Holm correction within pre-specified families.

## Citation and license

See [CITATION.cff](CITATION.cff). License: MIT.
