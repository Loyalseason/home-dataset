# Housing Prices Prediction with Linear Regression (Normal Equation)

## Project Overview
This project implements Linear Regression from scratch using the **Normal Equation** to predict housing prices. The dataset used is the [Housing Prices Dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset) from Kaggle.

The goal is to:
- Preprocess the dataset (handle missing values, encode categorical variables, scale numeric features).
- Implement Linear Regression without relying on scikit-learn’s regression models.
- Train and test the model.
- Evaluate the model using common regression metrics.


## Requirements
Make sure the following libraries are installed:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

## Dataset
Download the dataset from Kaggle:
[Housing Prices Dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset)

Place the file `Housing.csv` in the project root directory.

## How to Run
To run the project in Google Colab:

1. Upload the Jupyter notebook file (e.g., `LR-Student_AMOABENG.ipynb`) and `Housing.csv` to your Google Drive.
2. Open the notebook in [Google Colab](https://colab.research.google.com/).
3. Run all cells in order to execute the workflow.

The script will:
- Load and clean the dataset.
- Perform exploratory data analysis (EDA).
- Train the model using the Normal Equation.
- Make predictions on the test set.
- Evaluate the model using MSE, MAE, and R².

## Output
Sample console output includes:

- Dataset summary and missing values report.
- Model parameters (theta).
- Shapes of training and test splits.
- First 5 predicted vs actual prices.
- Evaluation metrics:
  - Mean Squared Error (MSE)
  - Mean Absolute Error (MAE)
  - R² Score

## Project Structure
```
.
├── LR-Student_AMOABENG.ipynb      # Main script with preprocessing, training, and evaluation
├── Housing.csv                    # Dataset (download from Kaggle)
├── README.md                      # Project instructions (this file)
└── AssignmentReport.pdf           # Detailed project report
```