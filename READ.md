# COMP-5011 Assignment 1 – Linear Regression on Housing Prices

## Overview

This assignment implements Linear Regression from scratch using Python and NumPy to predict housing prices based on a set of features. The goal is to understand the fundamentals of Linear Regression, data preprocessing, and model evaluation.

## Dataset

**Source:** Kaggle Housing Prices Dataset

**Features used:**
- `area` – Area in square feet
- `bedrooms` – Number of bedrooms
- `bathrooms` – Number of bathrooms
- `hotwaterheating` – Hot water heating (yes/no)
- `airconditioning` – Air conditioning (yes/no)

**Target variable:**
- `price` – Price of the house in dollars

## Project Structure

```
5011-A1-YourLastName/
│
├── LR-YourLastName.py        # Python code implementing the assignment
├── Assignment1_Report.pdf    # Detailed report with analysis, plots, and explanations
└── README.md                 # This file
```

## Steps Performed

### Data Preprocessing

- Loaded the dataset using pandas.
- Explored the dataset using `.info()`, `.head()`, and `.describe()`.
- Checked and handled missing values:
  - Numeric columns → median imputation.
  - Categorical columns → mode imputation.
- Scaled numeric features using `StandardScaler`.

### Exploratory Data Analysis

- Visualized relationships between features and price using:
  - Scatter plots for numeric features.
  - Box plots for categorical features.
  - Correlation heatmap for numeric features and target.

### Linear Regression Implementation

- Encoded categorical variables (`yes` → 1, `no` → 0).
- Split the data into training (80%) and testing (20%) sets.
- Implemented Linear Regression manually using NumPy and the Normal Equation.
- Fitted the model on training data and predicted prices for the test set.

### Model Evaluation

- Calculated evaluation metrics:
  - Mean Squared Error (MSE)
  - Mean Absolute Error (MAE)
  - R² Score
- Compared predicted vs. actual prices.

## How to Run

1. Ensure you have the required Python libraries installed:
   ```
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```
2. Place the `Housing.csv` dataset in the same folder as the Python script.
3. Run the notebook or Python script:
   ```
   python LR-YourLastName.py
   ```

**Outputs will include:**
- Parameter values (theta) for Linear Regression
- Predicted vs actual prices
- Evaluation metrics

## Notes

- All coding and analysis were done manually without using sklearn's Linear Regression for fitting, except for evaluation and splitting.
- Normal Equation was used to compute the optimal weights.
- Scaling numeric features improves convergence and ensures fair contribution of all features.