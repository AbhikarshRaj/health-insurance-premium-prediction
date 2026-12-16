# Health insurance premium prediction

How well can a model fitted on one year of insurance records estimate premiums in later years? This project compares 13 regression configurations on a 2017–2019 portfolio and evaluates a stacked ensemble on the final year.

## Results

**Extra Trees with randomized search** achieved the lowest recorded validation MAE of **142.79**. The RidgeCV stack reached **192.09 MAE** on the 2019 test set. Only the stack has a reported 2019 score, so the validation ranking cannot establish which model would perform best in 2019.

| Model | Year and split | MAE | RMSE | R² | MAPE |
| --- | --- | ---: | ---: | ---: | ---: |
| Linear regression | 2018 validation | 223.59 | 426.13 | 0.431 | 22.86% |
| Extra Trees, randomized search | 2018 validation | 142.79 | 313.04 | 0.693 | 13.64% |
| RidgeCV stack | 2018 validation | 161.96 | 340.65 | 0.636 | 15.44% |
| RidgeCV stack | 2019 test | 192.09 | 368.81 | 0.604 | 18.07% |

[Validation leaderboard](results/model_comparison.csv) · [Stack by year](results/stacking_all_results.csv) · [Final evaluation](results/stacking_final_test_results.csv)

The models learn log premiums. The evaluation converts predictions back to the original premium scale. The stack’s average absolute error rose by about 19% from validation to test.

![Distribution of insurance premiums across the portfolio](figures/premium_distribution.png)

## Reproduce the analysis

Use Python 3.14 and run these commands from the repository root in PowerShell.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
~~~

On Linux or macOS, use `.venv/bin/python` for the last two commands. Follow the [data instructions](data/README.md) to place the source CSV at `data/raw/insurance.csv`. Run each notebook from top to bottom in order, using a fresh kernel for each.

| Notebook | What it produces |
| --- | --- |
| [01 · Data preparation](notebooks/01_Data_Preparation.ipynb) | Audits dates, premiums and age progression, then writes `prepared_insurance.csv` |
| [02 · Exploratory analysis](notebooks/02_Exploratory_Data_Analysis.ipynb) | Examines missingness, [categorical associations](figures/categorical_associations.png) and distributions, then writes `cleaned.csv` |
| [03 · Preprocessing](notebooks/03_Preprocessing_Pipeline.ipynb) | Fits imputation, scaling and encoding on 2017, then saves the three splits and fitted pipeline |
| [04 · Model evaluation](notebooks/04_Model_Training_Evaluation.ipynb) | Compares linear, neighbor, kernel and tree models, tunes with Optuna and randomized search, and evaluates a RidgeCV stack |

The notebooks resolve paths from the repository root or its subdirectories. Training defaults to CPU and can take hours. For CUDA-enabled XGBoost, set `gpu_device` in notebook 04 to `"cuda"`. Generated files stay in `data/processed/`. The published results are snapshots of the original experiments.

## Interpretation and limitations

The [predictors](docs/data_dictionary.md) include claims costs and service counts from the reporting year. These may be unavailable when a premium is quoted. This is a retrospective analysis. Prospective pricing would require lagged features and a new evaluation. Individuals may also appear in multiple years, so the time split measures performance on later records without guaranteeing unseen individuals.
