# CreditRiskTFMBench

**A benchmark of tabular foundation models for credit risk prediction**

How much can a lender learn from a small number of observed defaults? This repository compares tabular foundation models with gradient boosting, neural networks and conventional credit models on two tasks. Probability of default (PD) is the likelihood that a borrower defaults. Loss given default (LGD) measures the share of exposure lost when a default occurs. The experiments study predictive performance, computational cost, the amount of labelled history available and the scarcity of defaults. [Read the paper](https://arxiv.org/abs/2605.18147)

## Explore the experiments

| Question | Analysis |
|---|---|
| How do the datasets differ in size, default rates and observed losses? | [Data exploration](notebooks/Data_Exploration.ipynb) |
| How well does each method rank default risk, estimate probabilities or predict losses? What does it cost to use? | **Experiment 1** · [PD performance and cost](notebooks/Experiment1.1-PD.ipynb) · [LGD performance and cost](notebooks/Experiment1.4-LGD.ipynb) |
| Do performance differences recur across datasets? | **Experiment 1** · [PD families](notebooks/Experiment1.3-PD-FamilyStat.ipynb) · [LGD families](notebooks/Experiment1.6-LGD-FamilyStat.ipynb) · All methods for [PD](notebooks/Experiment1.2-PD-Stat.ipynb) and [LGD](notebooks/Experiment1.5-LGD-Stat.ipynb) |
| How does performance change with the amount of labelled data? | **Experiment 2** · [PD learning curves](notebooks/Experiment2.1-PD.ipynb) · [LGD learning curves](notebooks/Experiment2.2-LGD.ipynb) |
| How does a shortage of observed defaults affect prediction? | **Experiment 3** · [Default scarcity](notebooks/Experiment3.ipynb) |

The executed notebooks contain figures and numerical results. The archived results tables accompany the original study. [Figure captions](output/CAPTIONS.md) · [Archived results tables](archive/results/All_Results.md)

### Reading the comparisons

Experiment 1 reports AUC and Brier score for PD, and R² and prediction errors for LGD. The statistical comparisons first average the five held-out fold scores within each dataset. Each dataset then contributes one paired observation. The family notebooks retain logistic or linear regression as the conventional reference and choose one representative each for boosting, deep learning and foundation models by the lowest mean rank across datasets. Median rank breaks a tie. The learning curves and bias analysis use the three highest-ranked foundation models per track. Selection and comparison use the same datasets, so these family results are exploratory. The all-method notebooks show how the picture changes with a broader comparison. [Statistical methods](src/utils/statistical_testing.py) · [Notebook settings](notebooks/CONFIG_NOTEBOOKS.yaml)

For the computational comparison, TALENT records search time (`hpo_time`), final fit or context preparation (`fit_time`) and held-out inference (`predict_time`) in seconds. A frozen foundation model can spend time preparing the context even when its pretrained weights stay fixed. Only measurements collected under the specified timing protocol enter these comparisons. [Timing configuration](config/experiment1/timing_methods.yaml)

### Data access

All PD datasets are public. The public LGD datasets are Freddie Mac single-family loan performance and LendingClub loans. Five additional LGD datasets are proprietary and appear under anonymised identifiers. The published tables and notebooks can be read directly. Reproducing fits requires the corresponding data and preprocessing. Raw borrower records, private preprocessing rules and row-level predictions are kept outside the public repository. [Freddie Mac data](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset) · [LendingClub data](https://www.kaggle.com/datasets/wordsforthewise/lending-club)

## Run the benchmark

Use Python 3.12. Install the project in a virtual environment and check which methods are available.

```bash
python -m pip install -e ".[local]"
creditrisktfmbench doctor
creditrisktfmbench list --show-profile
```

Each experiment has its own dataset, method and training settings under `config/`. CreditRiskTFMBench prepares the credit datasets and evaluates predictions. TALENT supplies model fitting, prediction and the registered method settings. Experiment 1 uses the configured tuning budget for methods that support a search. With the processed German Credit data installed, a single local run looks like this.

```bash
creditrisktfmbench experiment Experiment1 --task pd --dataset 0008.german --method LogReg
```

[Experiment configurations](config/) · [TALENT](https://github.com/LAMDA-Tabular/TALENT) · [Environment requirements](pyproject.toml) · [Cluster execution](VSC_RUN.md)

For learning curves, `creditrisktfmbench context-plan` saves nested training samples with a fixed test panel in each outer fold. For the default-prevalence experiment, `creditrisktfmbench prevalence-plan` keeps the nondefaults and progressively reduces the defaults in both training and evaluation. Both experiments use five outer folds and fixed model settings. Preview the full study with `creditrisktfmbench experiment Experiment2 --no-submit` or `creditrisktfmbench experiment Experiment3 --no-submit`. The two reference methods and the per-track foundation-model selection are shared. Use `creditrisktfmbench curve-point --help` to run a single setting. The row plans are saved under `output/<experiment>/manifests/` and each result records its plan fingerprint, actual row counts and score. [Context sampling settings](config/experiment2/context.yaml) · [Prevalence settings](config/experiment3/training.yaml)

## Analyse archived and new runs together

`archive/results/` holds the submitted benchmark. Independent runs write to `output/<experiment>/results/`. A source policy selects results by experiment and optionally by method. Assembling a snapshot creates a separate input tree and records the source of each result in `revision_sources.json`. This lets an analysis reproduce the archived experiments while using later results for selected methods. [Source policy](config/result_sources.yaml) · [Computational-cost policy](config/experiment1/timing_sources.yaml)

From PowerShell, choose a fresh destination and run the notebooks against it.

```powershell
python -m src.utils.revision_results archive/results output analysis/benchmark --policy config/experiment1/timing_sources.yaml
$env:TABPFN_ANALYSIS_ROOT = (Resolve-Path analysis/benchmark).Path
python -m src.utils.run_notebooks
```

During collection, `--allow-pending` lets the analysis use completed results. The pairwise statistical tests use their specified matched datasets. Executed notebooks, exported figures, captions and the combined results report are written under the snapshot's `output/` directory. [Notebook result checks](notebooks/Results_Checking.ipynb)

## Citation and licence

Please cite **Baesens et al. (2026), *Tabular Foundation Models for Credit Risk Prediction: A Dedicated Review and Empirical Comparison***. The benchmark code uses the MIT licence. Each dataset and model retains its own licence. [Preprint](https://doi.org/10.48550/arXiv.2605.18147) · [Citation metadata](CITATION.cff) · [MIT licence](LICENSE.txt)
