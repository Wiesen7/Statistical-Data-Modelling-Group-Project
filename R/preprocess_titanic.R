# =============================================================================
# Titanic Data Preprocessing Script
# =============================================================================
# This script performs preprocessing on the Titanic survival dataset including:
# - Reading raw CSV data
# - Median imputation of Age by Sex and Pclass
# - Feature engineering (title, family_size, age_group)
# - Setting factor variables
# - Saving cleaned data as RDS
# =============================================================================

# Set seed for reproducibility
set.seed(1023)

# Load required libraries
library(tidyverse)

# =============================================================================
# Read Data
# =============================================================================

# Read the raw Titanic data
titanic <- read_csv("data/Titanic_Survival_Data.csv", show_col_types = FALSE)

cat("Original data dimensions:", dim(titanic), "\n")
cat("Missing Age values:", sum(is.na(titanic$Age)), "\n")

# =============================================================================
# Median Imputation of Age by Sex and Pclass
# =============================================================================

# Calculate median age by sex and pclass
median_ages <- titanic %>%
  filter(!is.na(Age)) %>%
  group_by(Sex, Pclass) %>%
  summarise(median_age = median(Age), .groups = "drop")

cat("\nMedian ages by Sex and Pclass:\n")
print(median_ages)

# Impute missing ages with median by group
titanic <- titanic %>%
  left_join(median_ages, by = c("Sex", "Pclass")) %>%
  mutate(Age = ifelse(is.na(Age), median_age, Age)) %>%
  select(-median_age)

cat("\nMissing Age values after imputation:", sum(is.na(titanic$Age)), "\n")

# =============================================================================
# Feature Engineering
# =============================================================================

# Extract title from Name
titanic <- titanic %>%
  mutate(
    # Extract title from name (text between comma and period)
    Title = str_extract(Name, ",\\s*([A-Za-z]+)\\.") %>%
      str_replace_all(",\\s*|\\.", ""),
    
    # Create family size variable
    Family_Size = SibSp + Parch + 1,
    
    # Create age group variable
    Age_Group = case_when(
      Age < 12 ~ "Child",
      Age < 18 ~ "Teen",
      Age < 35 ~ "Young_Adult",
      Age < 60 ~ "Adult",
      TRUE ~ "Senior"
    )
  )

cat("\nTitle distribution:\n")
print(table(titanic$Title))

cat("\nFamily Size distribution:\n")
print(table(titanic$Family_Size))

cat("\nAge Group distribution:\n")
print(table(titanic$Age_Group))

# =============================================================================
# Set Factor Variables
# =============================================================================

titanic <- titanic %>%
  mutate(
    Survived = factor(Survived, levels = c(0, 1), labels = c("No", "Yes")),
    Pclass = factor(Pclass, levels = c(1, 2, 3), labels = c("First", "Second", "Third")),
    Sex = factor(Sex, levels = c("male", "female")),
    Embarked = factor(Embarked, levels = c("C", "Q", "S")),
    Title = factor(Title),
    Age_Group = factor(Age_Group, levels = c("Child", "Teen", "Young_Adult", "Adult", "Senior"))
  )

cat("\nData structure after preprocessing:\n")
str(titanic)

# =============================================================================
# Save Cleaned Data
# =============================================================================

# Save as RDS file
saveRDS(titanic, "data/titanic_cleaned.rds")

cat("\n=============================================================================\n")
cat("Preprocessing complete! Data saved to data/titanic_cleaned.rds\n")
cat("Final data dimensions:", dim(titanic), "\n")
cat("=============================================================================\n")
