import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

#Loading the Housing downloaded from Kaggle "https://www.kaggle.com/datasets/yasserh/housing-prices-dataset"
houseDataSet = pd.read_csv("Housing.csv")

#Performing basic exploration
#info() provides a summary of rows, columns, data types, and non-null counts.
print("summary of rows, colums, datatypes and non=null counts")
houseDataSet.info()
print("\n")

#head() displays the first 5 rows of the DataFrame for a quick overview.
print("first 5 rows")
print(houseDataSet.head())
print("\n")

# describe() shows summary statistics (count, mean, std, min, max, quartiles) for numeric columns
print(houseDataSet.describe())

print("Missing values per column:")
print(houseDataSet.isnull().sum())
print("\n")

# Fill missing values in numeric columns with the median value
numCols = houseDataSet.select_dtypes(include=['int64', 'float64']).columns
for col in numCols:
    houseDataSet[col] = houseDataSet[col].fillna(houseDataSet[col].median())
    
# Fill missing values in categorical columns with the mode (most frequent value)
categoriesCols = houseDataSet.select_dtypes(include=['object']).columns
for col in categoriesCols:
    houseDataSet[col] = houseDataSet[col].fillna(houseDataSet[col].mode()[0])

    # Select numeric features
numFeatures = ['area', 'bedrooms', 'bathrooms']
inputNum = houseDataSet[numFeatures]

# Scale numeric features
scaler = StandardScaler()
inputNum = scaler.fit_transform(inputNum)

# Convert back to DataFrame
inputNum = pd.DataFrame(inputNum, columns=numFeatures)

print(inputNum.head())


sns.set(style="whitegrid")

for feature in numFeatures:
    plt.figure(figsize=(6,4))
    sns.scatterplot(x=houseDataSet[feature], y=houseDataSet['price'])
    plt.title(f'{feature} vs Price')
    plt.xlabel(feature)
    plt.ylabel('Price')
    plt.show()

categoricalFeatures = ['hotwaterheating', 'airconditioning']

for feature in categoricalFeatures:
    plt.figure(figsize=(6,4))
    sns.boxplot(x=houseDataSet[feature], y=houseDataSet['price'])
    plt.title(f'{feature} vs Price')
    plt.xlabel(feature)
    plt.ylabel('Price')
    plt.show()

plt.figure(figsize=(6,4))
sns.heatmap(houseDataSet[numFeatures + ['price']].corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

# Encode categorical features (yes/no -> 1/0)
houseDataSet['hotwaterheating'] = houseDataSet['hotwaterheating'].map({'yes':1, 'no':0})
houseDataSet['airconditioning'] = houseDataSet['airconditioning'].map({'yes':1, 'no':0})

# Final features
houseFeatures = houseDataSet[numFeatures + ['hotwaterheating', 'airconditioning']]
housePrice  = houseDataSet['price']


houseTrain, houseTest, priceTrain, priceTest = train_test_split(
    houseFeatures, housePrice, test_size=0.2, random_state=42)

print("houseTrain shape:", houseTrain.shape)
print("houseTest shape:", houseTest.shape)
print("priceTrain shape:", priceTrain.shape)
print("priceTest shape:", priceTest.shape)

class NormalLinearRegression:
    def __init__(self) -> None:
        self.X = None
        self.Y = None
        self.theta = None

    def fit(self, X, Y):
        # Ensure X is 2D
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        # Add bias term (column of ones)
        X = np.concatenate([np.ones((X.shape[0], 1)), X], axis=1)
        self.X = X
        self.Y = Y.reshape(-1, 1)  # ensure column vector
        
        # Calculate theta using Normal Equation
        self.theta = np.linalg.pinv(X.T @ X) @ (X.T @ self.Y)
        return self.theta

    def predict(self, X):
        # Ensure X is 2D
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        # Add bias term
        X_b = np.concatenate([np.ones((X.shape[0], 1)), X], axis=1)
        return X_b @ self.theta


myLR = NormalLinearRegression()
theta = myLR.fit(houseTrain.to_numpy(), priceTrain.to_numpy())
print("Parameters (theta):")
print(theta)

# Predict prices
predictedPrices = testFeaturesB @ theta

# Show first 5 predictions vs actual
comparison = np.hstack([predictedPrices[:5], testPrices[:5]])
print("Predicted vs Actual (first 5 rows):")
print(comparison)

# Evaluation metrics
mse = mean_squared_error(testPrices, predictedPrices)
mae = mean_absolute_error(testPrices, predictedPrices)
r2 = r2_score(testPrices, predictedPrices)

print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"R² Score: {r2:.4f}")