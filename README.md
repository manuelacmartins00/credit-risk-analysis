# Credit Risk Analysis — Machine Learning Classification in R

Predictive modelling project for credit default classification. The analysis applies a rigorous statistical and ML pipeline to a real-world credit dataset, comparing several classification algorithms and interpreting their results.

## Objective

> Predict whether a credit applicant will default, and identify which variables are most predictive of credit risk.

## Dataset

`CreditDataset.csv` — credit application records with demographic, financial, and behavioural features.

> Place `CreditDataset.csv` in the project root before running the script.

## Methodology

1. **Exploratory Data Analysis**
   - Distribution analysis, correlation matrix (`corrplot`)
   - Statistical association tests (Kendall's tau, Cramér's V)

2. **Data Cleaning & Preprocessing**
   - Missing value imputation with group median (custom function)
   - Outlier detection and treatment
   - Encoding of categorical variables

3. **Modelling**

| Model | Library |
|-------|---------|
| Logistic Regression | base R |
| Decision Tree | `rpart` |
| Random Forest | `randomForest` |
| Support Vector Machine | `e1071` |
| Neural Network | `nnet` |

4. **Evaluation:** Accuracy, Precision, Recall, F1, AUC-ROC, confusion matrices

5. **Interpretability:** Variable importance plots with `vip`

## Tech Stack

- **R** 4.x
- `caret`, `rpart`, `randomForest`, `e1071`, `nnet`
- `ggplot2`, `GGally`, `corrplot`, `pROC`
- `dplyr`, `tidyr`, `stringr`

## Usage

```r
# Install required packages (first time only)
install.packages(c("dplyr", "ggplot2", "caret", "tidyr", "stringr",
                   "e1071", "nnet", "corrplot", "GGally", "Kendall",
                   "lsr", "rcompanion", "MLmetrics", "rpart",
                   "rpart.plot", "partykit", "pROC", "randomForest"))

# Run the analysis
source("credit_risk_analysis.R")
```

## Author

Manuel Martins
