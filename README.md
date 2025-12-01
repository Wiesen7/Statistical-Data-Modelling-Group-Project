# Statistical Data Modelling Group Project

## Overview

This project analyzes the Titanic survival dataset using multiple machine learning models. It includes data preprocessing, exploratory data analysis, and predictive modeling with model comparison.

## Project Structure

```
stat-modeling-group-project/
├── R/
│   └── preprocess_titanic.R    # Data preprocessing script
├── analysis/
│   ├── modeling.R              # Model training and evaluation
│   └── report_template.Rmd     # R Markdown report template
├── data/
│   └── Titanic_Survival_Data.csv  # Raw dataset
├── output/                     # Generated outputs (models, metrics)
├── .gitignore
├── LICENSE                     # MIT License
├── README.md
└── stat-modeling-group-project.Rproj  # RStudio/Posit Cloud project file
```

## Requirements

### R Packages

Install the required packages:

```r
install.packages(c(
  "tidyverse",
  "caret",
  "randomForest",
  "nnet",
  "knitr",
  "kableExtra",
  "rmarkdown"
))
```

## Usage

### 1. Data Preprocessing

Run the preprocessing script to clean and transform the data:

```r
source("R/preprocess_titanic.R")
```

This script:
- Reads the raw Titanic CSV data
- Imputes missing Age values using median by Sex and Pclass
- Creates new features (Title, Family_Size, Age_Group)
- Converts categorical variables to factors
- Saves the cleaned data as `data/titanic_cleaned.rds`

### 2. Model Training

Run the modeling script to train and evaluate models:

```r
source("analysis/modeling.R")
```

This script:
- Loads the preprocessed data
- Splits data 70/30 for training/testing (seed: 1023)
- Trains three models with 5-fold cross-validation:
  - Logistic Regression (glm)
  - Random Forest
  - Neural Network (nnet)
- Evaluates models on test data
- Selects champion model based on CV ROC
- Saves metrics to `output/model_metrics.csv`
- Saves champion model to `output/champion_model.rds`

### 3. Generate Report

Knit the R Markdown report for a comprehensive analysis:

```r
rmarkdown::render("analysis/report_template.Rmd")
```

## Posit Cloud Setup

This project is ready for Posit Cloud:

1. Upload the project to Posit Cloud
2. Open the `.Rproj` file
3. Install required packages
4. Run the scripts in order

## Features

### Data Preprocessing

- **Median Imputation**: Missing ages are imputed using median values grouped by Sex and Pclass
- **Title Extraction**: Extracts titles (Mr., Mrs., Miss., etc.) from passenger names
- **Family Size**: Combines SibSp and Parch to create family size variable
- **Age Groups**: Categorizes passengers into Child, Teen, Young_Adult, Adult, Senior

### Models

| Model | Description |
|-------|-------------|
| GLM | Logistic regression baseline |
| Random Forest | Ensemble tree-based model |
| Neural Network | Multi-layer perceptron (nnet) |

### Evaluation Metrics

- Accuracy
- Sensitivity (Recall)
- Specificity
- Precision
- F1 Score
- ROC AUC (Cross-validation)

## Reproducibility

All random operations use `set.seed(1023)` for reproducibility.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.