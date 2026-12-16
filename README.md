# Health Insurance Premium Prediction Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=flat&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-189AB4?style=flat)
![Optuna](https://img.shields.io/badge/Optuna-Hyperparameter%20Optimization-0055D4?style=flat)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=flat&logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat&logo=jupyter&logoColor=white)

An end-to-end machine learning regression project for predicting health insurance premiums using historical insurance portfolio data, statistical analysis, feature engineering, hyperparameter optimization, and ensemble learning.

The project investigates how demographic characteristics, policy information, geographical factors, healthcare utilization, and historical insurance records contribute to insurance premium estimation.

It covers the complete machine learning workflow, from raw data preparation and exploratory data analysis to model development, optimization, temporal validation, and final evaluation on an independent testing year.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Dataset Description](#dataset-description)
- [Project Architecture](#project-architecture)
- [Data Preparation](#1-data-preparation)
- [Exploratory Data Analysis](#2-exploratory-data-analysis)
- [Data Preprocessing](#3-data-preprocessing)
- [Machine Learning Models](#4-machine-learning-models)
- [Hyperparameter Optimization](#5-hyperparameter-optimization)
- [Model Comparison](#6-model-comparison)
- [Stacking Ensemble](#7-stacking-ensemble)
- [Model Evaluation](#8-model-evaluation)
- [Final Model Performance](#9-final-model-performance)
- [Key Findings](#key-findings)
- [Project Structure](#project-structure)
- [Technologies Used](#technologies-used)
- [Installation and Execution](#installation-and-execution)
- [Model Persistence](#model-persistence)
- [Limitations](#limitations)
- [Conclusion](#conclusion)

---

## Project Overview

Health insurance premiums are influenced by several interconnected factors, including age, policy characteristics, insurance tenure, geographical location, medical service utilization, and claims expenditure.

Traditional linear regression models may struggle to capture complex nonlinear relationships and interactions between these variables.

This project explores the effectiveness of multiple machine learning algorithms in estimating health insurance premiums and evaluates their ability to generalize across different reporting years.

The analysis uses insurance portfolio observations from **2017, 2018, and 2019**, following a chronological evaluation strategy that preserves the temporal structure of the dataset.

### Project Highlights

| Component | Description |
|---|---|
| Problem Type | Supervised Machine Learning |
| Machine Learning Task | Regression |
| Target Variable | Insurance Premium |
| Original Dataset | 228,711 observations |
| Original Variables | 42 |
| Selected Predictors | 27 |
| Transformed Features | 55 |
| Model Configurations | 15 |
| Training Period | 2017 |
| Validation Period | 2018 |
| Testing Period | 2019 |
| Optimization Techniques | Bayesian Optimization and Randomized Search |
| Best Validation Model | Extra Trees Regressor – Randomized Search |
| Final Evaluated Model | Stacking Regressor with RidgeCV |
| Final Test R² | 0.6039 |
| Final Test MAPE | 18.0709% |

---

## Problem Statement

Accurately estimating health insurance premiums is a challenging regression problem due to the heterogeneous nature of insured individuals, differences in policy structures, variations in healthcare expenditure, and changes in insurance portfolios over time.

The primary research question addressed in this project is:

> How accurately can machine learning models estimate health insurance premiums using demographic, policy-related, geographical, and healthcare utilization characteristics, and how well do these models generalize to subsequent reporting years?

The project evaluates traditional regression algorithms, tree-based ensemble methods, gradient boosting, and stacking techniques to understand their predictive capabilities.

---

## Project Objectives

- Perform comprehensive data cleaning and integrity validation on a large health insurance portfolio.
- Identify eligible insurance renewal observations.
- Investigate relationships between insurance premiums and potential predictors.
- Analyze missing values, outliers, skewness, and feature distributions.
- Develop a reusable preprocessing pipeline using Scikit-learn.
- Prevent information leakage during preprocessing and model training.
- Compare multiple regression algorithms under consistent evaluation conditions.
- Optimize model hyperparameters using Bayesian Optimization and Randomized Search.
- Develop a stacking ensemble combining multiple regression algorithms.
- Evaluate predictive performance using chronological training, validation, and testing datasets.
- Save trained models and preprocessing pipelines for efficient re-execution.

---

## Dataset Description

The dataset contains historical health insurance portfolio information across three consecutive reporting years.

Each observation represents an insured individual associated with an insurance policy during a particular reporting period.

### Original Dataset

| Reporting Year | Observations |
|---|---:|
| 2017 | 78,459 |
| 2018 | 73,970 |
| 2019 | 76,282 |
| **Total** | **228,711** |

### Feature Categories

| Category | Example Variables | Description |
|---|---|---|
| Demographic | `age`, `gender` | Characteristics of insured individuals |
| Policy Information | `type_policy`, `type_product` | Insurance policy and product classifications |
| Insurance Tenure | `seniority_insured`, `seniority_policy` | Duration of insurance relationships |
| Coverage | `reimbursement`, `exposure_time` | Coverage characteristics and exposure duration |
| Distribution | `distribution_channel` | Insurance distribution channel |
| Healthcare Utilization | `n_medical_services` | Number of medical services used |
| Claims Information | `cost_claims_year` | Annual claims expenditure |
| Geographical | `n_insured_pc`, `n_insured_mun`, `n_insured_prov` | Geographical distribution of insured individuals |
| Regional Indicators | `IICIMUN`, `IICIPROV` | Municipality and province-level indicators |
| Contextual Variables | `C_H`, `C_GI`, `C_II`, and related variables | Additional regional and contextual characteristics |

### Target Variable

The target variable is `premium`, representing the recorded insurance premium associated with an insured individual.

A natural logarithmic transformation was applied to the target variable during model training to reduce the influence of extreme premium values and improve the distribution of the target.

Additional information is available in the [Data Dictionary](docs/data_dictionary.md).

### Dataset Availability

The original dataset and processed datasets are excluded from this repository because they contain individual insurance records and identifiers.

Instructions for preparing the dataset are available in the [Dataset Documentation](data/README.md).

---

## Project Architecture

The project follows a structured machine learning workflow.

```mermaid
flowchart TD
    A[Raw Insurance Dataset] --> B[Data Cleaning and Validation]
    B --> C[Renewal Record Selection]
    C --> D[Exploratory Data Analysis]
    D --> E[Feature Selection]
    E --> F[Chronological Data Splitting]

    F --> G[Training Data - 2017]
    F --> H[Validation Data - 2018]
    F --> I[Testing Data - 2019]

    G --> J[Fit Preprocessing Pipeline]
    J --> K[Train Regression Models]

    K --> L[Hyperparameter Optimization]
    H --> L

    L --> M[Model Comparison]
    M --> N[Stacking Ensemble Development]

    N --> O[Final Model Evaluation]
    I --> O

    O --> P[Performance Metrics and Predictions]
```

The implementation is organized into four sequential Jupyter notebooks, each responsible for a specific stage of the machine learning workflow.

---

# 1. Data Preparation

**Notebook:** [01_Data_Preparation.ipynb](notebooks/01_Data_Preparation.ipynb)

The initial stage focuses on establishing a reliable and consistent dataset for subsequent analysis and modelling.

### 1.1 Renewal Record Selection

The analysis focuses on existing insurance renewal observations.

Eligible records were selected using the following conditions:

```python
df_renewal = df_original.loc[
    (df_original["lapse"] == 2) &
    (df_original["new_business"] == "No")
].copy()
```

This selection produced **162,656 renewal observations** from the original insurance portfolio.

### 1.2 Data Integrity Validation

Several data quality checks were performed before developing the machine learning models.

- Duplicate observation detection
- Identifier consistency verification
- Policy and insured relationship validation
- Date conversion and chronological validation
- Effective date and lapse date consistency checks
- Missing premium detection
- Zero and negative premium validation
- Age consistency across reporting years
- Insurance tenure validation

Repeated insured individuals across reporting years were retained because they represent legitimate longitudinal observations.

### 1.3 Data Cleaning Summary

| Processing Stage | Records Removed | Remaining Records |
|---|---:|---:|
| Original Dataset | — | 228,711 |
| Renewal Record Selection | 66,055 | 162,656 |
| Age Consistency Validation | 27 | 162,629 |
| Insurance Tenure Validation | 99 | 162,530 |
| Training-Specific Outlier Removal | 856 | 161,674 |

The final modelling datasets contain **161,674 observations** across the three reporting years.

---

# 2. Exploratory Data Analysis

**Notebook:** [02_Exploratory_Data_Analysis.ipynb](notebooks/02_Exploratory_Data_Analysis.ipynb)

Exploratory Data Analysis (EDA) was conducted to understand the statistical properties of the dataset, identify potential data quality issues, and investigate relationships between predictors and insurance premiums.

### 2.1 Univariate Analysis

The distribution of individual variables was examined using:

- Descriptive statistics
- Histograms
- Kernel Density Estimation (KDE)
- Box plots
- Quantile–Quantile (Q–Q) plots
- Skewness and kurtosis measurements
- Frequency distributions

### 2.2 Missing Value Analysis

Missing values were investigated across the complete dataset and individual reporting years.

The analysis included:

- Missing value counts and percentages
- Missingness patterns
- Missingness overlap between predictors
- Variables sharing identical missingness patterns
- Relationships between missingness and observed characteristics

These findings informed the development of the final imputation strategy and missing-value indicators.

### 2.3 Categorical Feature Analysis

Categorical variables were investigated to understand their distributions, relationships, and changes across reporting periods.

Cramér's V was used to measure associations between categorical predictors.

![Categorical Feature Associations](figures/categorical_associations.png)

### 2.4 Insurance Premium Distribution

The original insurance premium distribution exhibited substantial positive skewness and high kurtosis.

![Insurance Premium Distribution](figures/premium_distribution.png)

A relatively small number of high-premium observations contributed to the long right tail of the distribution.

To address this, a natural logarithmic transformation was applied.

### 2.5 Target Variable Transformation

The transformed target variable was calculated as:

$$
y_{\text{log}} = \ln(y)
$$

Where:

- $y$ represents the original insurance premium.
- $y_{\text{log}}$ represents the log-transformed insurance premium.

The transformation produced the following changes.

| Statistical Measure | Original Premium | Log-Transformed Premium |
|---|---:|---:|
| Skewness | 4.1659 | -1.2977 |
| Excess Kurtosis | 45.4898 | 3.8011 |

The transformation substantially reduced the magnitude of skewness and excess kurtosis.

Model predictions were subsequently converted back to the original premium scale.

$$
\hat{y} = e^{\hat{y}_{\text{log}}}
$$

All reported performance metrics were calculated using the original premium units.

### 2.6 Feature Relationship Analysis

The relationships between predictors and the target variable were investigated using:

- Correlation analysis
- Mutual information
- LOWESS smoothing
- Scatter plots
- Group-based distribution comparisons
- Year-wise feature distribution analysis

These techniques supported the investigation of nonlinear relationships and potential interactions between insurance characteristics.

---

# 3. Data Preprocessing

**Notebook:** [03_Preprocessing_Pipeline.ipynb](notebooks/03_Preprocessing_Pipeline.ipynb)

A reusable preprocessing pipeline was developed using Scikit-learn's `Pipeline`, `FeatureUnion`, and `ColumnTransformer` utilities.

The objective was to apply consistent transformations across training, validation, and testing datasets while minimizing preprocessing-related information leakage.

## 3.1 Chronological Data Splitting

The dataset was divided according to reporting year.

| Dataset | Reporting Year | Observations | Purpose |
|---|---:|---:|---|
| Training | 2017 | 55,108 | Model development and preprocessing |
| Validation | 2018 | 53,521 | Hyperparameter optimization and model comparison |
| Testing | 2019 | 53,045 | Final model evaluation |
| **Total** | | **161,674** | |

Chronological splitting preserves the temporal ordering of observations and provides an assessment of model generalization across subsequent reporting periods.

## 3.2 Outlier Treatment

Outlier detection was performed on selected numerical predictors using the Interquartile Range (IQR) method.

The upper threshold was defined as:

$$
IQR = Q_3 - Q_1
$$

$$
Upper\ Bound = Q_3 + 3 \times IQR
$$

The following predictors were selected for outlier treatment:

- `n_insured_pc`
- `IICIMUN`

A total of **856 unique training observations** were removed.

The outlier thresholds were calculated using the training dataset only. Validation and testing observations were preserved to maintain their original distributions.

## 3.3 Feature Selection

A total of 27 predictors were selected for the final modelling pipeline.

| Feature Type | Number of Features |
|---|---:|
| Numerical Features | 19 |
| Nominal Categorical Features | 7 |
| Ordinal Categorical Features | 1 |
| **Total** | **27** |

Identifiers, lapse-related information, contract dates, and reporting year were excluded from the final predictor set.

## 3.4 Numerical Feature Pipeline

Numerical features were processed using:

1. **StandardScaler** — Standardizes numerical features to comparable scales.
2. **KNNImputer** — Estimates missing values using five nearest observations.
3. **Missing Indicators** — Preserves information about originally missing values.

```python
numerical_pipeline = Pipeline([
    ("scaling", StandardScaler()),

    ("imputation", KNNImputer(
        n_neighbors=5,
        add_indicator=True
    ))
])
```

Scaling was performed before distance-based imputation to prevent variables with larger numerical ranges from dominating nearest-neighbor calculations.

## 3.5 Nominal Categorical Feature Pipeline

Nominal categorical variables were processed using constant-value imputation and one-hot encoding.

```python
nominal_pipeline = Pipeline([
    ("missing_values", SimpleImputer(
        strategy="constant",
        fill_value="Missing"
    )),

    ("encoding", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])
```

The encoder supports previously unseen categories during validation and testing.

## 3.6 Ordinal Feature Pipeline

The ordinal variable was processed while preserving the predefined ordering of its categories.

```text
H1 < H2 < H3 < H4 < H5 < H6
```

The pipeline included:

- Most-frequent-value imputation
- Ordinal encoding
- Standardization
- Missing-value indicators

## 3.7 Final Preprocessed Dataset

The preprocessing pipeline transformed the original 27 predictors into 55 machine learning features.

| Dataset | Observations | Original Predictors | Transformed Features |
|---|---:|---:|---:|
| Training | 55,108 | 27 | 55 |
| Validation | 53,521 | 27 | 55 |
| Testing | 53,045 | 27 | 55 |

The fitted preprocessing pipeline was serialized using Joblib for subsequent model development and prediction.

---

# 4. Machine Learning Models

**Notebook:** [04_Model_Training_Evaluation.ipynb](notebooks/04_Model_Training_Evaluation.ipynb)

Multiple regression algorithms were implemented to compare different approaches to insurance premium prediction.

The models were selected to represent linear, distance-based, kernel-based, tree-based, boosting, and ensemble learning techniques.

| Algorithm | Learning Approach | Purpose |
|---|---|---|
| Linear Regression | Linear Model | Establish baseline performance |
| K-Nearest Neighbors | Distance-Based Learning | Capture local relationships |
| Support Vector Regression | Kernel-Based Learning | Model nonlinear relationships using an RBF kernel |
| Decision Tree | Tree-Based Learning | Capture nonlinear decision rules |
| Random Forest | Bagging Ensemble | Reduce prediction variance through multiple trees |
| Extra Trees | Randomized Tree Ensemble | Capture complex feature interactions using randomized splits |
| XGBoost | Gradient Boosting | Sequentially improve predictive performance |
| Stacking Regressor | Ensemble Learning | Combine predictions from multiple regression algorithms |

The same chronological training and validation periods were used throughout the model comparison process.

---

# 5. Hyperparameter Optimization

Hyperparameter optimization was conducted to improve predictive performance and investigate the sensitivity of each algorithm to its configuration.

Two optimization approaches were implemented.

## 5.1 Bayesian Optimization using Optuna

Optuna was used to explore hyperparameter combinations for the following algorithms:

- K-Nearest Neighbors
- Support Vector Regression
- Decision Tree
- Random Forest
- Extra Trees
- XGBoost

The optimization process evaluated candidate configurations using validation performance.

### Hyperparameters Investigated

| Model | Hyperparameters |
|---|---|
| KNN | Number of neighbors, weighting strategy, distance metric |
| SVR | Regularization parameter, gamma, epsilon |
| Decision Tree | Maximum depth, minimum samples per split, minimum samples per leaf, pruning parameter |
| Random Forest | Number of estimators, tree depth, feature selection, minimum sample requirements |
| Extra Trees | Number of estimators, maximum depth, feature selection, splitting parameters |
| XGBoost | Learning rate, maximum depth, number of estimators, subsampling, regularization |

## 5.2 Randomized Search

Additional optimization was performed on the Extra Trees Regressor using `RandomizedSearchCV`.

A predefined chronological validation split was implemented using `PredefinedSplit`.

This ensured that candidate models were trained using 2017 observations and evaluated using 2018 observations.

### Search Configuration

| Parameter | Configuration |
|---|---|
| Search Method | RandomizedSearchCV |
| Number of Iterations | 40 |
| Evaluation Metric | Negative Mean Absolute Error |
| Validation Strategy | Predefined Chronological Split |
| Random State | 42 |

### Selected Extra Trees Hyperparameters

| Hyperparameter | Selected Value |
|---|---:|
| `n_estimators` | 800 |
| `max_depth` | 25 |
| `min_samples_split` | 5 |
| `min_samples_leaf` | 2 |
| `max_features` | 0.8 |
| `bootstrap` | False |
| `random_state` | 42 |

This configuration achieved the lowest recorded validation MAE across all evaluated model configurations.

---

# 6. Model Comparison

All models were evaluated using the 2018 validation dataset.

Four regression metrics were used to compare predictive performance:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Coefficient of Determination (R²)
- Mean Absolute Percentage Error (MAPE)

## 6.1 Validation Performance

The following table presents all 15 evaluated model configurations, ranked by validation MAE.

| Rank | Model | MAE ↓ | RMSE ↓ | R² ↑ | MAPE (%) ↓ |
|---:|---|---:|---:|---:|---:|
| 1 | **Extra Trees – Randomized Search** | **142.79** | **313.04** | **0.6927** | **13.64** |
| 2 | Extra Trees – Bayesian Optimization | 149.18 | 325.07 | 0.6687 | 14.25 |
| 3 | Stacking – RidgeCV | 161.96 | 340.65 | 0.6361 | 15.44 |
| 4 | Random Forest – Bayesian Optimization | 164.59 | 344.81 | 0.6272 | 15.96 |
| 5 | XGBoost – Bayesian Optimization | 167.65 | 347.08 | 0.6223 | 15.84 |
| 6 | Random Forest | 167.94 | 348.25 | 0.6197 | 16.34 |
| 7 | SVR – Bayesian Optimization | 169.09 | 370.96 | 0.5685 | 16.19 |
| 8 | Extra Trees | 171.76 | 358.49 | 0.5970 | 16.59 |
| 9 | Support Vector Regression | 174.32 | 369.66 | 0.5715 | 16.52 |
| 10 | Decision Tree – Bayesian Optimization | 177.61 | 361.32 | 0.5907 | 17.36 |
| 11 | XGBoost | 178.53 | 361.99 | 0.5891 | 17.18 |
| 12 | K-Nearest Neighbors | 184.20 | 378.06 | 0.5518 | 18.53 |
| 13 | KNN – Bayesian Optimization | 184.20 | 378.06 | 0.5518 | 18.53 |
| 14 | Decision Tree | 193.78 | 380.10 | 0.5470 | 19.31 |
| 15 | Linear Regression | 223.59 | 426.13 | 0.4306 | 22.86 |

**↓ Lower is better | ↑ Higher is better**

## 6.2 Impact of Hyperparameter Optimization

The following comparison illustrates the improvement achieved through hyperparameter optimization.

| Model | Baseline MAE | Best Tuned MAE | MAE Reduction |
|---|---:|---:|---:|
| K-Nearest Neighbors | 184.20 | 184.20 | 0.00% |
| Support Vector Regression | 174.32 | 169.09 | 3.00% |
| Decision Tree | 193.78 | 177.61 | 8.34% |
| Random Forest | 167.94 | 164.59 | 1.99% |
| XGBoost | 178.53 | 167.65 | 6.10% |
| Extra Trees | 171.76 | 142.79 | 16.87% |

### Observations

- Extra Trees achieved the strongest validation performance after randomized hyperparameter optimization.
- Tree-based ensemble methods generally outperformed the linear regression baseline.
- Hyperparameter optimization produced different levels of improvement across algorithms.
- KNN optimization selected the same configuration as the baseline model.
- The stacking ensemble outperformed all untuned individual regression models.

The optimized Extra Trees model reduced validation MAE by approximately **36.14%** relative to Linear Regression.

---

# 7. Stacking Ensemble

A stacking ensemble was developed to investigate whether combining different regression algorithms could improve predictive generalization.

Stacking allows a secondary regression model to learn how predictions from multiple base estimators should be combined.

## 7.1 Ensemble Architecture

The stacking model consists of two learning levels.

### Level 0 — Base Learners

| Base Learner | Contribution |
|---|---|
| XGBoost | Learns nonlinear relationships through gradient boosting |
| Extra Trees | Captures complex feature interactions using randomized decision trees |
| Ridge Regression | Provides regularized linear predictions |
| K-Nearest Neighbors | Captures local similarities between observations |

### Level 1 — Meta Learner

**RidgeCV** was used as the final estimator to learn a regularized linear combination of the base-model predictions.

```mermaid
flowchart TD
    A[Insurance Features] --> B[Fold-Specific Preprocessing]

    B --> C[XGBoost]
    B --> D[Extra Trees]
    B --> E[Ridge Regression]
    B --> F[K-Nearest Neighbors]

    C --> G[Out-of-Fold Predictions]
    D --> G
    E --> G
    F --> G

    G --> H[RidgeCV Meta Learner]
    H --> I[Predicted Log Premium]
    I --> J[Exponential Transformation]
    J --> K[Final Insurance Premium Prediction]
```

## 7.2 Base Model Configuration

| Model | Configuration |
|---|---|
| XGBoost | 300 estimators, learning rate 0.05, maximum depth 5 |
| Extra Trees | 300 estimators, maximum depth 20, maximum features 0.8 |
| Ridge Regression | Alpha = 1.0 |
| KNN | 20 neighbors, uniform weighting, Euclidean distance |

## 7.3 Group-Based Cross-Validation

The stacking ensemble was developed using five-fold `GroupKFold` cross-validation.

The insurance policy identifier, `ID_policy`, was used as the grouping variable.

```python
group_cv = GroupKFold(n_splits=5)

folds = list(
    group_cv.split(
        X_stack_train,
        y_stack_train_log,
        groups=stack_train_df["ID_policy"]
    )
)
```

This approach ensured that observations belonging to the same insurance policy remained within the same fold during the generation of out-of-fold predictions.

Each base estimator was combined with its own preprocessing pipeline, allowing preprocessing transformations to be fitted within individual training folds.

## 7.4 RidgeCV Meta Learner

The RidgeCV estimator evaluated multiple regularization strengths.

```python
meta_model = RidgeCV(
    alphas=np.logspace(-3, 3, 13),
    cv=folds,
    scoring="neg_mean_absolute_error"
)
```

| Configuration | Value |
|---|---|
| Meta Learner | RidgeCV |
| Cross-Validation | 5-Fold GroupKFold |
| Grouping Variable | ID_policy |
| Candidate Alpha Values | 13 |
| Selected Alpha | 31.6228 |
| Passthrough | False |

The meta learner receives predictions from the four base estimators and learns how to combine them into a final premium estimate.

The final stacking model was evaluated separately on the 2019 testing dataset.

---

# 8. Model Evaluation

Model performance was evaluated using four complementary regression metrics to assess absolute prediction errors, large prediction deviations, explained variance, and relative prediction accuracy.

All evaluation metrics were calculated after reversing the logarithmic transformation of the predicted premiums.

## 8.1 Mean Absolute Error (MAE)

MAE measures the average absolute difference between actual and predicted insurance premiums.

$$
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
$$

MAE provides an interpretable measure of prediction error in the original premium units.

**Interpretation:** Lower values indicate better predictive performance.

## 8.2 Root Mean Squared Error (RMSE)

RMSE measures the square root of the average squared prediction errors.

$$
RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
$$

RMSE assigns greater weight to large prediction errors, making it useful for identifying models that produce substantial prediction deviations.

**Interpretation:** Lower values indicate better predictive performance.

## 8.3 Coefficient of Determination (R²)

R² measures the proportion of variation in the target variable explained by the regression model.

$$
R^2 = 1-\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
{\sum_{i=1}^{n}(y_i-\bar{y})^2}
$$

**Interpretation:** Values closer to 1 indicate a greater proportion of explained variation.

## 8.4 Mean Absolute Percentage Error (MAPE)

MAPE measures the average absolute prediction error relative to the actual insurance premium.

$$
MAPE = \frac{100}{n}\sum_{i=1}^{n}
\left|\frac{y_i-\hat{y}_i}{y_i}\right|
$$

MAPE provides a percentage-based interpretation of prediction errors.

**Interpretation:** Lower percentages indicate better predictive performance. The metric is sensitive to small actual premium values.

### Mathematical Notation

| Symbol | Description |
|---|---|
| $n$ | Total number of observations |
| $y_i$ | Actual insurance premium |
| $\hat{y}_i$ | Predicted insurance premium |
| $\bar{y}$ | Mean actual insurance premium |

---

# 9. Final Model Performance

The final stacking ensemble was evaluated across the training, validation, and independent testing datasets.

The 2019 dataset was reserved for the final evaluation of the stacking model.

## 9.1 Stacking Ensemble Evaluation

| Model | Dataset | Observations | MAE | RMSE | R² | MAPE (%) |
|---|---|---:|---:|---:|---:|---:|
| Stacking – RidgeCV | Training – 2017 | 55,108 | 125.0563 | 300.3965 | 0.7023 | 12.1094 |
| Stacking – RidgeCV | Validation – 2018 | 53,521 | 161.9581 | 340.6539 | 0.6361 | 15.4437 |
| **Stacking – RidgeCV** | **Final Test – 2019** | **53,045** | **192.0886** | **368.8088** | **0.6039** | **18.0709** |

## 9.2 Final Test Results

| Evaluation Metric | Final Test Performance |
|---|---:|
| **Mean Absolute Error (MAE)** | **192.0886** |
| **Root Mean Squared Error (RMSE)** | **368.8088** |
| **Coefficient of Determination (R²)** | **0.6039** |
| **Mean Absolute Percentage Error (MAPE)** | **18.0709%** |
| **Total Test Observations** | **53,045** |

## 9.3 Interpretation of Final Results

### Mean Absolute Error — 192.0886

The stacking ensemble produced an average absolute prediction error of approximately 192.09 premium units across the 2019 testing dataset.

### Root Mean Squared Error — 368.8088

The difference between RMSE and MAE indicates the presence of relatively large prediction errors for some observations.

These larger deviations have a greater influence on RMSE because the metric squares individual prediction errors.

### Coefficient of Determination — 0.6039

The stacking ensemble explained approximately **60.39% of the observed variation** in insurance premiums within the independent 2019 testing dataset.

The remaining variation reflects information and relationships that the model did not capture through the available predictors.

### Mean Absolute Percentage Error — 18.0709%

The model produced an average absolute percentage error of approximately **18.07%** across the testing observations.

This represents the average magnitude of relative prediction errors compared with actual insurance premiums.

## 9.4 Prediction Error Analysis

Individual prediction errors were calculated using the difference between actual and predicted premiums.

$$
Residual_i = y_i-\hat{y}_i
$$

$$
Absolute\ Error_i = |y_i-\hat{y}_i|
$$

The final testing predictions produced the following absolute error distribution.

| Error Statistic | Premium Units |
|---|---:|
| Median Absolute Error | 124.50 |
| Mean Absolute Error | 192.09 |
| 90th Percentile Absolute Error | 376.80 |

Approximately half of the testing observations had an absolute prediction error below 124.50 premium units.

Approximately 90% of predictions had an absolute error below 376.80 premium units.

The difference between the median and mean absolute errors indicates that a smaller proportion of larger errors contributed substantially to the overall MAE.

## 9.5 Generalization Across Reporting Years

| Metric | Training – 2017 | Validation – 2018 | Testing – 2019 |
|---|---:|---:|---:|
| MAE | 125.0563 | 161.9581 | 192.0886 |
| RMSE | 300.3965 | 340.6539 | 368.8088 |
| R² | 0.7023 | 0.6361 | 0.6039 |
| MAPE | 12.1094% | 15.4437% | 18.0709% |

The evaluation demonstrates a gradual reduction in predictive performance across subsequent reporting years.

Between validation and testing:

- MAE increased by approximately **18.60%**.
- RMSE increased by approximately **8.27%**.
- R² decreased by **0.0322**.
- MAPE increased by approximately **2.63 percentage points**.

The results highlight the importance of evaluating insurance prediction models across different reporting periods.

The observed performance differences may reflect changes in the insurance portfolio, predictor distributions, relationships between variables, and model generalization.

## 9.6 Best Validation Model vs. Final Evaluated Model

| Metric | Extra Trees – Randomized Search | Stacking – RidgeCV |
|---|---:|---:|
| Evaluation Dataset | Validation – 2018 | Validation – 2018 |
| MAE | **142.7893** | 161.9581 |
| RMSE | **313.0417** | 340.6539 |
| R² | **0.6927** | 0.6361 |
| MAPE | **13.6372%** | 15.4437% |

The optimized Extra Trees Regressor achieved the strongest validation performance.

The stacking ensemble was evaluated on the independent 2019 testing dataset to investigate the temporal generalization of a combined regression architecture.

Since only the stacking ensemble was evaluated on the final testing dataset, the available results do not establish which of these two models performs better on 2019 observations.

### Evaluation Result Files

- [Model Comparison Results](results/model_comparison.csv)
- [Stacking Training, Validation and Testing Results](results/stacking_all_results.csv)
- [Final Testing Results](results/stacking_final_test_results.csv)

---

## Key Findings

### 1. Nonlinear Models Improved Predictive Performance

Linear Regression achieved a validation R² of 0.4306, while the optimized Extra Trees Regressor achieved an R² of 0.6927.

The improvement suggests that nonlinear relationships and interactions between insurance characteristics contribute meaningfully to premium estimation.

### 2. Hyperparameter Optimization Improved Model Performance

The Extra Trees Regressor achieved the largest improvement through hyperparameter optimization, reducing validation MAE from 171.76 to 142.79.

The optimized model achieved approximately 36.14% lower validation MAE than the Linear Regression baseline.

### 3. Target Transformation Reduced Distributional Skewness

Logarithmic transformation reduced the magnitude of premium skewness from 4.1659 to 1.2977 and substantially reduced excess kurtosis.

This reduced the influence of extreme premium values during model fitting.

### 4. Ensemble Learning Produced Competitive Results

The stacking ensemble achieved a validation MAE of 161.9581 and outperformed every untuned individual regression model evaluated in the project.

The optimized Extra Trees model achieved a lower validation error than the stacking ensemble.

### 5. Temporal Evaluation Revealed Generalization Challenges

The stacking ensemble's R² decreased from 0.7023 during training to 0.6039 during independent testing.

The increase in prediction errors across reporting periods demonstrates the importance of chronological evaluation when modelling insurance portfolio data.

---

## Project Structure

```text
health-insurance-premium-prediction/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   ├── 01_Data_Preparation.ipynb
│   ├── 02_Exploratory_Data_Analysis.ipynb
│   ├── 03_Preprocessing_Pipeline.ipynb
│   └── 04_Model_Training_Evaluation.ipynb
│
├── data/
│   ├── README.md
│   ├── raw/                         # Local dataset
│   │   └── insurance.csv
│   └── processed/                   # Generated locally
│       ├── prepared_insurance.csv
│       ├── cleaned.csv
│       ├── train.csv
│       ├── validation.csv
│       ├── test.csv
│       ├── preprocessing_bundle.joblib
│       ├── saved_models/
│       └── model_results/
│
├── results/
│   ├── model_comparison.csv
│   ├── stacking_all_results.csv
│   └── stacking_final_test_results.csv
│
├── figures/
│   ├── premium_distribution.png
│   └── categorical_associations.png
│
└── docs/
    └── data_dictionary.md
```

Raw datasets, intermediate datasets, serialized models, individual predictions, and computational caches are generated or maintained locally and excluded from version control.

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| SciPy | Statistical analysis |
| Statsmodels | Statistical modelling and LOWESS analysis |
| Scikit-learn | Preprocessing, machine learning and evaluation |
| XGBoost | Gradient boosting regression |
| Optuna | Bayesian hyperparameter optimization |
| Joblib | Model serialization, caching and parallel execution |
| JupyterLab | Interactive development and experimentation |
| Git and GitHub | Version control and project documentation |

---

## Installation and Execution

### Prerequisites

- Python 3.14
- Git
- JupyterLab
- An authorized copy of the original insurance dataset

### 1. Clone the Repository

```bash
git clone https://github.com/Aum-Tailor/health-insurance-premium-prediction.git
```

```bash
cd health-insurance-premium-prediction
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Prepare the Dataset

Create the following directory structure and place the original dataset inside the `raw` directory.

```text
data/
└── raw/
    └── insurance.csv
```

The original column names and reporting-year observations must be preserved.

Refer to the [Dataset Documentation](data/README.md) for additional details.

### 6. Launch JupyterLab

```bash
python -m jupyterlab
```

### 7. Execute the Notebooks

Run the notebooks sequentially using a fresh kernel for each notebook.

| Order | Notebook | Output |
|---:|---|---|
| 01 | [Data Preparation](notebooks/01_Data_Preparation.ipynb) | Prepared insurance dataset |
| 02 | [Exploratory Data Analysis](notebooks/02_Exploratory_Data_Analysis.ipynb) | Statistical analysis, visualizations and cleaned dataset |
| 03 | [Preprocessing Pipeline](notebooks/03_Preprocessing_Pipeline.ipynb) | Transformed datasets and fitted preprocessing pipeline |
| 04 | [Model Training and Evaluation](notebooks/04_Model_Training_Evaluation.ipynb) | Trained models, optimization results and evaluation metrics |

All dataset paths are resolved relative to the project directory.

---

## Model Persistence

Training multiple ensemble models and performing hyperparameter optimization on a large dataset can require substantial computational resources.

Joblib serialization was implemented to save fitted models and preprocessing objects, allowing repeated evaluation without unnecessary retraining.

### Saved Artifacts

- Fitted preprocessing pipeline
- Linear Regression model
- Baseline and optimized KNN models
- Baseline and optimized SVR models
- Baseline and optimized Decision Tree models
- Baseline and optimized Random Forest models
- Baseline and optimized Extra Trees models
- Randomized Search Extra Trees model
- Baseline and optimized XGBoost models
- Stacking ensemble

### Execution Controls

The modelling notebook includes execution flags that control model training and hyperparameter optimization.

```python
RETRAIN = False
RETUNE = False
CONTINUE_TUNING = False
```

| Configuration | Behaviour |
|---|---|
| `RETRAIN = False` | Load an existing trained model when available |
| `RETRAIN = True` | Retrain the selected model |
| `RETUNE = False` | Reuse an existing optimized model when available |
| `RETUNE = True` | Perform hyperparameter optimization again |
| `CONTINUE_TUNING = True` | Continue the configured SVR optimization study |

When a required model is unavailable, the corresponding training or optimization process is executed.

Generated models are stored locally in:

```text
data/processed/saved_models/
```

The trained model files are excluded from GitHub due to their size and the presence of fitted information derived from the underlying dataset.

The latest evaluation reused all 15 saved model configurations. Some original artifacts were trained using Scikit-learn 1.9.1 and subsequently loaded using Scikit-learn 1.8.0, which produced compatibility warnings. Recreating the original training environment or retraining locally is recommended when reproducing serialized model results.

---

## Limitations

Several considerations are important when interpreting the results of this project.

- **Temporal variation:** Insurance portfolio characteristics and premium distributions may change across reporting years.
- **Repeated observations:** The same insured individual may appear in multiple reporting periods. The chronological evaluation therefore measures performance on later observations, including returning individuals.
- **Feature availability:** Annual claims expenditure and medical service utilization may be unavailable at the beginning of an insurance coverage period. The current analysis represents retrospective premium estimation.
- **Validation-based model selection:** Hyperparameter optimization repeatedly uses the 2018 validation dataset, which can lead to optimistic validation estimates.
- **Final model comparison:** Independent 2019 testing was performed for the stacking ensemble. Other optimized models were compared using validation performance.
- **Data availability:** The original insurance portfolio is required to reproduce the complete analysis.

The reported results should be interpreted within the context of the available dataset and experimental design.

---

## Conclusion

This project demonstrates the development of a complete machine learning workflow for health insurance premium prediction using a large historical insurance portfolio.

The analysis began with 228,711 insurance observations and incorporated renewal selection, data integrity validation, exploratory statistical analysis, feature preprocessing, chronological data splitting, regression modelling, and hyperparameter optimization.

A total of 15 model configurations were evaluated to investigate the predictive capabilities of different machine learning approaches.

The **Extra Trees Regressor optimized through Randomized Search** achieved the strongest validation performance, obtaining an R² of **0.6927** and a MAPE of **13.6372%**.

The **Stacking Regressor with RidgeCV**, combining XGBoost, Extra Trees, Ridge Regression, and K-Nearest Neighbors, achieved the following performance on 53,045 independent testing observations from 2019.

| Metric | Final Result |
|---|---:|
| MAE | 192.0886 |
| RMSE | 368.8088 |
| R² | 0.6039 |
| MAPE | 18.0709% |

The results demonstrate the predictive value of nonlinear regression techniques, hyperparameter optimization, and ensemble learning for insurance premium estimation.

The project also highlights the importance of data quality, reproducible preprocessing, group-aware cross-validation, and temporal evaluation when developing machine learning models for longitudinal insurance data.
