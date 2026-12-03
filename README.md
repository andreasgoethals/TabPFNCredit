# TabPFNCredit

**A benchmark of tabular foundation models for credit risk prediction**

A lender needs to estimate both the probability that a borrower will default (PD) and the fraction of exposure it will lose if a default occurs (LGD). Historical defaults can be scarce even in large loan datasets. This project asks how much a model pretrained on other tables can learn from these limited observations, how it compares with gradient boosting, neural networks and the linear models widely used in credit risk, and what each option costs to train and to run.

The preprint compares **33 classifiers on 14 PD datasets** and **27 regressors on 7 LGD datasets**. TabPFN-3 and TabICL v2 were among the strongest models on average, particularly at smaller sample sizes and under severe class imbalance. The revision adds seven newer foundation models and a measured computational-cost comparison, bringing the planned Experiment 1 roster to **40 classifiers and 34 regressors**. The revision notebooks show the results available in their latest saved snapshot. [Preprint](https://arxiv.org/abs/2605.18147v3) · [Archived analysis tables](archive/results/All_Results.md)

## Explore the results

| Research question | Experiment | Where to start |
|---|---|---|
| How do the datasets differ in size, default frequency and observed losses? | **Dataset inventory**: size, predictor counts, default prevalence and the shape of the realised-loss distribution. | [Data exploration](notebooks/Data_Exploration.ipynb) |
| How well do models rank borrowers by default risk and predict the severity of losses? | **1. Predictive performance** across datasets, with five-fold cross-validation. AUC, Brier score and R² alongside calibration, paired model comparisons and computational cost. | [PD benchmark](notebooks/Experiment1.1-PD.ipynb) · [LGD benchmark](notebooks/Experiment1.4-LGD.ipynb) |
| Does any ranking survive once all datasets are considered together? | **1. Statistical comparison** using dataset-level ranks, including omnibus tests, average-rank diagrams, pairwise win percentages, multiplicity-corrected pairwise tests and a Bayesian equivalence analysis — once over the whole roster, once over the family representatives. | [PD roster](notebooks/Experiment1.2-PD-Stat.ipynb) · [PD families](notebooks/Experiment1.3-PD-FamilyStat.ipynb) · [LGD roster](notebooks/Experiment1.5-LGD-Stat.ipynb) · [LGD families](notebooks/Experiment1.6-LGD-FamilyStat.ipynb) |
| What happens when a lender has less historical data? | **2. Data scarcity** compares selected models at common dataset sizes. Each size is set before splitting the data into folds. | [PD learning curves](notebooks/Experiment2.1-PD.ipynb) · [LGD learning curves](notebooks/Experiment2.2-LGD.ipynb) |
| How does performance change as defaults become rare? | **3. Class imbalance** progressively reduces the minority fraction on eligible PD datasets. Both training and evaluation use the resulting prevalence, and the analysis reports average precision adjusted for it. | [Low-default datasets](notebooks/Experiment3.ipynb) |

The executed research notebooks above contain the figures and their underlying summaries. The [archived tables](archive/results/All_Results.md) document the original experiments. [Figure captions](output/CAPTIONS.md) accompany the figures.

### How the statistical comparisons work

For each dataset we average the scores from its five held-out folds. Each dataset then contributes one paired comparison, regardless of its size. We rank methods by AUC for default prediction and R² for loss prediction. The win matrix shows the percentage of matched datasets on which one method strictly beats another. Fold wins are a separate descriptive result.

The Friedman test asks whether the methods' ranks differ across datasets. Pairwise Wilcoxon tests with Holm correction compare actual scores. The Shaffer-adjusted matrix compares mean ranks. A Bayesian signed-rank analysis estimates the evidence for differences larger than 0.01 AUC or R² in either direction and for differences within that margin. With seven LGD datasets, small differences are difficult to resolve. [Statistical methods](src/utils/statistical_testing.py) · [Demšar (2006)](https://jmlr.org/papers/v7/demsar06a.html)

The family notebooks keep logistic regression (PD) or linear regression (LGD) as the reference baseline. Among eligible methods with complete results, the lowest median dataset rank selects the foundation model, boosting model and deep neural network. Ties use mean rank, then the method identifier. These representatives were selected and compared on the same datasets, so the family comparisons are exploratory. [Notebook selections](notebooks/CONFIG_NOTEBOOKS.yaml)

### Computational cost

The revision measures what each deployment costs, separating hyperparameter search, the final fit (for a frozen in-context model, preparing its training context) and held-out inference. The Experiment 1 notebooks show the three stages on a shared logarithmic scale, the median time per fold, the share of total measured time spent in each stage, the performance–cost frontier, and the recurring inference cost per 1,000 scored rows. TALENT records `hpo_time` (search), `fit_time` (final fit or context setup) and `predict_time` (inference) in seconds. The comparison covers foundation models on one H100 GPU and CatBoost and logistic or linear regression on CPU. The figures therefore compare the cost of these deployments. The timing profile and source policy are documented in the [cluster runbook](VSC_RUN.md#timing-the-paper-methods).

### Data availability

All 14 PD datasets are public. The public LGD datasets are Freddie Mac single-family loan performance (LGD1) and LendingClub loans (LGD2). The remaining five LGD datasets are proprietary and appear throughout under anonymised paper identifiers. [Freddie Mac data](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset) · [LendingClub data](https://www.kaggle.com/datasets/wordsforthewise/lending-club)

The public repository excludes raw records, private preprocessing rules and row-level predictions. The public analysis tables can be read directly on GitHub. Recomputing the full benchmark requires access to the processed inputs, or to the original inputs and their preprocessing rules.

## Analyse archived and new runs together

Results live in two trees: the submitted benchmark in `archive/results/` and new runs in `output/<experiment>/results/`. A **snapshot** selects which tree supplies each result, by experiment and optionally by method. It records those choices in `revision_sources.json` and can be moved after assembly.

```powershell
python -m src.utils.revision_results archive/results output analysis/20261201 --policy config/result_sources.yaml
$env:TABPFN_ANALYSIS_ROOT = (Resolve-Path analysis/20261201).Path
python -m src.utils.run_notebooks
```

The supplied [source policy](config/result_sources.yaml) takes the archive as the default and the seven revision models from the new tree, preserving the original results for every other method. To include only new TabPFN-3.5 results, use this Experiment 1 entry:

```yaml
experiment1:
  source: archive
  methods: {tabpfn_v3_5: new}
```

For the computational-cost comparison, use [the timing source policy](config/experiment1/timing_sources.yaml). It also selects the timed reruns of earlier foundation models and the regression and CatBoost baselines. During collection, add `--allow-pending` and choose a fresh snapshot directory. A missing replacement stays absent and is recorded in the manifest. Descriptive figures can show partial results. The cross-dataset tests require complete scores. For the final analysis, omit `--allow-pending` to require all selected replacements.

Running the notebooks writes into the selected snapshot, with executed notebooks with their figures under `output/<experiment>/notebooks/`, PDF exports under `output/<experiment>/figures/`, and `CAPTIONS.md` and `All_Results.md` directly under `output/`. The archive is the default when no snapshot is selected and the archived data are installed. [Notebook result checks](notebooks/Results_Checking.ipynb)

## Run the benchmark

Use a checkout of this repository and a Python 3.12 virtual environment. From the repository root, run:

```bash
python -m pip install -e ".[local]"
tabpfncredit doctor
tabpfncredit list --show-profile
```

Each experiment has a folder under `config/`. Its `data.yaml` selects datasets and split settings, `methods.yaml` selects learners, and `training.yaml` sets the training or sweep parameters. With the configured dataset inventory, the selected model's packages and weights, and a compatible GPU for this example, a single local run takes the form:

```bash
tabpfncredit experiment Experiment1 --task pd --dataset 0008.german --method tabpfn_v3_5
```

The expanded Experiment 1 comparison includes **TabPFN-3.5, LimiX-2-1016, NVIDIA Kumo Tabular, Mitra-v2, EXAONE Tabular, Causilo 1.5 and Xiaomi-TabLDM** for both tasks. The archived roster includes TabFM. Experiments 2 and 3 retain their own method selections. [Revision methods](config/experiment1/methods.yaml) · [Archived methods](config/experiment1/paper_methods.yaml) · [Experiment configurations](config/)

Model execution uses TALENT. The revision uses a pinned fork for fold indices, training-row sampling, model fitting, prediction and timings. Each method with a training-row limit receives its sample **after the fold is formed**. Validation and test observations keep their fold membership. Dataset-specific transformations and credit-risk metrics live in TabPFNCredit. [TALENT](https://github.com/LAMDA-Tabular/TALENT) · [Dependency specification](pyproject.toml)

Experiment 1 runs each method once per outer fold. Methods marked `supports_hpo` in TALENT are tuned on training-fold validation data (20 Optuna trials in the benchmark). Other methods use their registered settings. The fold record's `used_hpo` field identifies an actual search. Experiments 2 and 3 use their submitted fixed-configuration results in the paper analysis.

For wICE submission instructions and the environments used in the experiments, see the [cluster runbook](VSC_RUN.md) and [runtime locks](config/vsc/).

Each completed Experiment 1 result has a JSON file with fold-level metrics and an NPZ file with predictions. Timing tables use verified revision measurements. The archive preserves predictions and scores. The original run measured the phases differently, so its durations are excluded from comparisons. A cached tuning configuration supplies no measurement of the original search. Experiments 2 and 3 store their sweep metrics in packed JSON files.

## Diagnostic checks for default prediction

Two checks examine findings specific to individual datasets. The Vehicle Loan analysis compares Real-TabPFN and TabPFN v2 on the same held-out observations at matched training sizes. This measures sensitivity to the checkpoint choice. The comparison cannot establish whether a dataset occurred in pretraining. The HMEQ analysis investigates the unusually high default-prediction score: it traces the predictors to the raw file, looks for duplicate or near-duplicate records across the split, refits without debt-to-income, and reports how the model rankings change when HMEQ is excluded. Both live in the [PD benchmark notebook](notebooks/Experiment1.1-PD.ipynb).

## Citation and licence

Please cite **Baesens et al. (2026), *Tabular Foundation Models for Credit Risk Prediction: A Dedicated Review and Empirical Comparison***. The citation file contains the full author list and preprint identifier. The benchmark code uses the MIT licence. Each underlying dataset, model implementation and checkpoint retains its own licence. [Preprint](https://doi.org/10.48550/arXiv.2605.18147) · [Citation metadata](CITATION.cff) · [MIT licence](LICENSE.txt)
