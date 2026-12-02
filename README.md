# TabPFNCredit

**A benchmark of tabular foundation models for credit risk prediction**

A lender needs to estimate both the probability that a borrower will default (PD) and the fraction of exposure it will lose if a default occurs (LGD). Historical defaults can be scarce even in large loan portfolios. This project asks how much a model pretrained on other tables can learn from these limited observations, and how it compares with gradient boosting, neural networks and the linear models widely used in credit risk.

The accompanying paper compares **33 classifiers on 14 PD datasets** and **27 regressors on 7 LGD datasets**. TabPFN-3 and TabICLv2 were among the strongest models on average in that study, particularly at smaller sample sizes and under severe class imbalance. This repository also supports follow-up comparisons with newer models. [Paper on arXiv](https://arxiv.org/abs/2605.18147v3) · [Archived analysis tables](archive/results/All_Results.md)

## Explore the results

| Research question | Experiment | Where to start |
|---|---|---|
| How well do models rank borrowers by default risk and predict the severity of losses? | **1. Predictive performance** across portfolios, with five-fold cross-validation. The notebooks report AUC, calibration, regression accuracy and differences across datasets. | [PD benchmark](notebooks/Experiment1.1-PD.ipynb) · [LGD benchmark](notebooks/Experiment1.4-LGD.ipynb) |
| What happens when a lender has less historical data? | **2. Data scarcity** compares selected models at common dataset sizes. Each size is set before splitting the data into folds. | [PD learning curves](notebooks/Experiment2.1-PD.ipynb) · [LGD learning curves](notebooks/Experiment2.2-LGD.ipynb) |
| How does performance change as defaults become rare? | **3. Class imbalance** progressively reduces the minority fraction on eligible PD datasets. Both training and evaluation use the resulting prevalence. The analysis includes average precision adjusted for that prevalence. | [Low-default portfolios](notebooks/Experiment3.ipynb) |

The statistical notebooks report paired dataset differences, win percentages and multiplicity-adjusted comparisons of mean ranks. The data exploration notebook describes the datasets. Experiment 0 is the pilot for checking the execution pipeline. [All notebooks](notebooks/)

The family notebooks rank methods within each dataset by AUC for PD and R² for LGD. Within foundation models, gradient boosting and deep tabular networks, the lowest median rank determines the representative. Ties use mean rank, then the method’s registry name. Selection uses methods with all five folds on every dataset for that task. Logistic regression (PD) and linear regression (LGD) are fixed comparators. [Notebook exclusions](notebooks/CONFIG_NOTEBOOKS.yaml)

### Data availability

All 14 PD datasets are public. The public LGD portfolios are Freddie Mac single-family loan performance (LGD1) and LendingClub loans (LGD2). The five proprietary LGD portfolios retain the anonymous labels PropLGD1 through PropLGD5. [Freddie Mac data](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset) · [LendingClub data](https://www.kaggle.com/datasets/wordsforthewise/lending-club)

The public repository excludes raw records, private preprocessing rules and row-level predictions. The public analysis tables can be read directly on GitHub. Recomputing the full benchmark requires access to the processed inputs or the original inputs and their preprocessing rules.

Two PD datasets used anonymous labels in the archived analysis. Their paper IDs and on-disk identifiers are stable.

| Archived label | Paper ID | Public source | Original training file |
|---|---|---|---|
| PropPD1 | PD13 | [Bank Loan Status Dataset](https://www.kaggle.com/datasets/zaurbegiev/my-dataset) | `credit_train.csv` (100,000 rows) |
| PropPD2 | PD14 | [Loan Default Prediction – Imperial College London](https://www.kaggle.com/competitions/loan-default-prediction) | `train_v2.csv` (105,471 rows) |

## Run the benchmark

Use a checkout of this repository and a Python 3.12 virtual environment. From the repository root, run:

```bash
python -m pip install -e ".[local]"
tabpfncredit doctor
tabpfncredit list --show-profile
```

From an existing checkout, `python -m src.utils.cli doctor` and `python -m src.utils.cli list --show-profile` also work with an older console launcher. Use the project environment with its matching TALENT package.

Each experiment has a folder under `config/`. Its `data.yaml` selects datasets and split settings, `methods.yaml` selects learners, and `training.yaml` sets the training or sweep parameters. With the configured dataset inventory, the selected model's packages and weights, and a compatible GPU for this example, a single local run takes the form:

```bash
tabpfncredit experiment Experiment1 --task pd --dataset 0008.german --method tabpfn_v3_5
```

The Experiment 1 revision selects **TabPFN-3.5, LimiX-2-1016, NVIDIA Kumo Tabular, Mitra-v2, EXAONE Tabular, Causilo and Xiaomi-TabLDM** for both tasks. The archived roster includes TabFM. Experiments 2 and 3 retain their own method selections. [Revision methods](config/experiment1/methods.yaml) · [Archived methods](config/experiment1/paper_methods.yaml) · [Experiment configurations](config/)

Model execution uses TALENT. The revision uses a pinned fork for fold indices, training-row sampling, model fitting, prediction and timings. Each method with a training-row limit receives its sample **after the fold is formed**. Validation and test observations keep their fold membership. Dataset-specific transformations and credit-risk metrics live in TabPFNCredit. For models with no tuning stage, the benchmark copies the default predictions into the HPO comparison so both tables have consistent coverage. [TALENT](https://github.com/LAMDA-Tabular/TALENT) · [Dependency specification](pyproject.toml)

On KU Leuven's wICE cluster, use the matching container profile. Preview a revision run with `bash scripts/vsc.sh --tfm-revision experiment Experiment1 --no-submit`. The paper runtime and the newer foundation-model runtime have separate locks and output locations. Package ranges in a fresh install can resolve differently from the captured environments. [Cluster runbook](VSC_RUN.md) · [Runtime locks](config/vsc/)

Use `causilo_v1_0` and `causilo_v1_5` to select the original and 1.5 weights explicitly. New fold records carry the architecture, backend package and checkpoint revision when TALENT can identify them. The original Experiment 1 revision used the historical ID `causilo`. Its 105 folds record backend 1.5.0; that package's default loads Causilo 1.5 with eight estimators. The checkpoint revision for that campaign is reconstructed from the pinned software and wICE cache. Keep these results as one model in comparisons. [Causilo 1.5 release](https://pypi.org/project/causilo/1.5.0/)

The computational-cost comparison reruns the paper's foundation models and its CatBoost, linear and logistic regression baselines. Results use TALENT's `fit_time`, `predict_time` and `hpo_time` in seconds. The timing profile and source policy are documented in the [cluster runbook](VSC_RUN.md#timing-the-paper-methods).

## Analyse archived and new runs together

Each completed Experiment 1 result has a JSON file with fold-level metrics and an NPZ file with predictions. Revision records include training, hyperparameter-search and inference times. Older records may lack a search duration or contain zero for an unmeasured duration. Experiments 2 and 3 store the sweep metrics in packed JSON files.

The paper results live in `archive/results/`. New runs use `output/<experiment>/results/`. A separate analysis snapshot lets the notebooks combine them while preserving both sources. Select an experiment's default source and any method-specific exceptions in the [source policy](config/result_sources.yaml). The supplied policy selects the seven revision models for Experiment 1 and uses the archive for the other experiments. To include only new TabPFN-3.5 results, use this Experiment 1 entry:

```yaml
experiment1:
  source: archive
  methods: {tabpfn_v3_5: new}
```

With the result trees available locally, assemble the selection into a new directory. Set `TABPFN_ANALYSIS_ROOT` in the same shell before running the notebooks.

```bash
python -m src.utils.revision_results archive/results output analysis/review --policy config/result_sources.yaml
export TABPFN_ANALYSIS_ROOT="$PWD/analysis/review"
python -m src.utils.run_notebooks
```

In PowerShell, set `$env:TABPFN_ANALYSIS_ROOT = (Resolve-Path analysis/review).Path`. The snapshot records each result's source in `revision_sources.json`. Open a fresh, executed notebook in `output/<experiment>/notebooks/` inside the snapshot. Its figures are embedded in the notebook. The same output tree holds PDF exports, `CAPTIONS.md` and `All_Results.md`. The archive is the default when running the analysis without a selected snapshot and the archived data are installed. [Notebook result checks](notebooks/Results_Checking.ipynb)

## Citation and licence

Please cite **Baesens et al. (2026), *Tabular Foundation Models for Credit Risk Prediction: A Dedicated Review and Empirical Comparison***. The citation file contains the full author list and preprint identifier. The benchmark code uses the MIT licence. Each underlying dataset, model implementation and checkpoint retains its own licence. [Preprint](https://doi.org/10.48550/arXiv.2605.18147) · [Citation metadata](CITATION.cff) · [MIT licence](LICENSE.txt)

The experiment and storage layout follows the [research repository template](https://github.com/andreasgoethals/0.-Template).
