# =============================================================================
# Titanic Survival Modeling Script
# =============================================================================
# This script performs predictive modeling on the Titanic dataset including:
# - 70/30 train/test split
# - Multiple models: glm, randomForest, nnet
# - 5-fold Cross-Validation
# - Model comparison and champion selection
# - Saving metrics and champion model
# =============================================================================

# Set seed for reproducibility
set.seed(1023)

# Load required libraries
library(tidyverse)
library(caret)
library(randomForest)
library(nnet)

# =============================================================================
# Load Preprocessed Data
# =============================================================================

# Load cleaned data
titanic <- readRDS("data/titanic_cleaned.rds")

cat("Data loaded successfully!\n")
cat("Dimensions:", dim(titanic), "\n\n")

# Select features for modeling
model_data <- titanic %>%
  select(Survived, Pclass, Sex, Age, SibSp, Parch, Fare, 
         Title, Family_Size, Age_Group) %>%
  drop_na()

cat("Modeling data dimensions (after dropping NA):", dim(model_data), "\n\n")

# =============================================================================
# Train/Test Split (70/30)
# =============================================================================

set.seed(1023)
train_index <- createDataPartition(model_data$Survived, p = 0.7, list = FALSE)
train_data <- model_data[train_index, ]
test_data <- model_data[-train_index, ]

cat("Training set size:", nrow(train_data), "\n")
cat("Test set size:", nrow(test_data), "\n\n")

# =============================================================================
# Set up 5-Fold Cross-Validation
# =============================================================================

ctrl <- trainControl(
  method = "cv",
  number = 5,
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final"
)

# =============================================================================
# Model Training
# =============================================================================

cat("Training models with 5-fold cross-validation...\n\n")

# 1. Logistic Regression (glm)
cat("Training Logistic Regression (glm)...\n")
set.seed(1023)
glm_model <- train(
  Survived ~ .,
  data = train_data,
  method = "glm",
  family = "binomial",
  trControl = ctrl,
  metric = "ROC"
)
cat("GLM training complete.\n\n")

# 2. Random Forest
cat("Training Random Forest...\n")
set.seed(1023)
rf_model <- train(
  Survived ~ .,
  data = train_data,
  method = "rf",
  trControl = ctrl,
  metric = "ROC",
  tuneLength = 3
)
cat("Random Forest training complete.\n\n")

# 3. Neural Network (nnet)
cat("Training Neural Network (nnet)...\n")
set.seed(1023)
nnet_model <- train(
  Survived ~ .,
  data = train_data,
  method = "nnet",
  trControl = ctrl,
  metric = "ROC",
  tuneLength = 3,
  trace = FALSE,
  MaxNWts = 1000
)
cat("Neural Network training complete.\n\n")

# =============================================================================
# Cross-Validation Results
# =============================================================================

cat("=============================================================================\n")
cat("Cross-Validation Results (5-Fold)\n")
cat("=============================================================================\n\n")

# Collect CV results
cv_results <- resamples(list(
  GLM = glm_model,
  RandomForest = rf_model,
  NeuralNet = nnet_model
))

cat("Summary of CV Results:\n")
print(summary(cv_results))

# =============================================================================
# Test Set Evaluation
# =============================================================================

cat("\n=============================================================================\n")
cat("Test Set Evaluation\n")
cat("=============================================================================\n\n")

# Function to calculate metrics
calculate_metrics <- function(model, test_data, model_name) {
  predictions <- predict(model, newdata = test_data)
  probs <- predict(model, newdata = test_data, type = "prob")
  
  cm <- confusionMatrix(predictions, test_data$Survived)
  
  tibble(
    Model = model_name,
    Accuracy = cm$overall["Accuracy"],
    Sensitivity = cm$byClass["Sensitivity"],
    Specificity = cm$byClass["Specificity"],
    Precision = cm$byClass["Precision"],
    F1 = cm$byClass["F1"],
    CV_ROC = max(model$results$ROC)
  )
}

# Calculate metrics for all models
metrics <- bind_rows(
  calculate_metrics(glm_model, test_data, "Logistic Regression (GLM)"),
  calculate_metrics(rf_model, test_data, "Random Forest"),
  calculate_metrics(nnet_model, test_data, "Neural Network (nnet)")
)

cat("Model Performance Metrics:\n")
print(metrics)

# =============================================================================
# Select Champion Model
# =============================================================================

cat("\n=============================================================================\n")
cat("Champion Model Selection\n")
cat("=============================================================================\n\n")

# Select champion based on highest CV ROC
champion_idx <- which.max(metrics$CV_ROC)
champion_name <- metrics$Model[champion_idx]

cat("Champion Model:", champion_name, "\n")
cat("CV ROC:", metrics$CV_ROC[champion_idx], "\n")
cat("Test Accuracy:", metrics$Accuracy[champion_idx], "\n\n")

# Get champion model object
champion_model <- switch(
  as.character(champion_idx),
  "1" = glm_model,
  "2" = rf_model,
  "3" = nnet_model
)

# =============================================================================
# Save Results
# =============================================================================

cat("Saving results...\n")

# Create output directory if it doesn't exist
if (!dir.exists("output")) {
  dir.create("output")
}

# Save metrics
write_csv(metrics, "output/model_metrics.csv")
cat("Metrics saved to output/model_metrics.csv\n")

# Save champion model
saveRDS(champion_model, "output/champion_model.rds")
cat("Champion model saved to output/champion_model.rds\n")

# Save all models for comparison
all_models <- list(
  glm = glm_model,
  rf = rf_model,
  nnet = nnet_model
)
saveRDS(all_models, "output/all_models.rds")
cat("All models saved to output/all_models.rds\n")

cat("\n=============================================================================\n")
cat("Modeling complete!\n")
cat("=============================================================================\n")
