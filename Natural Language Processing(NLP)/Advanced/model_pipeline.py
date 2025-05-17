# Demonstrates a basic ML pipeline with:
# A) Classification on imbalanced data (with oversampling)
# B) Regression on synthetic data
# Includes train/test split and evaluation metrics.

# --- Imports for data handling and metrics ---
import numpy as np
from collections import Counter
import sys
sys.stdin.reconfigure(encoding='utf-8')
sys.stdout.reconfigure(encoding='utf-8')

# Splitting data into train/test
from sklearn.model_selection import train_test_split
# Models
from sklearn.linear_model import LogisticRegression, LinearRegression
# Classification metrics
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)
# Regression metrics
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score
)

# === Part A: Classification on Imbalanced Data ===

# 1) Create labels: 90 of class 0, 10 of class 1 → 90:10 imbalance
y = np.array([0]*90 + [1]*10)
# 2) Create a dummy feature array: numbers 0–99 reshaped to 100×1
X = np.arange(100).reshape(-1, 1)

print("Original class distribution:", Counter(y))
# A naive classifier could predict all zeros and be 90% accurate—misleading!

# 3) Simple Oversampling of minority class:
#    We duplicate minority samples so class counts match.
minority_mask = (y == 1)
X_min = X[minority_mask]
y_min = y[minority_mask]
# Calculate how many times to duplicate to reach ~90 samples
dup_factor = len(y[y==0]) // len(y_min) - 1
X_balanced = np.vstack([X, np.repeat(X_min, dup_factor, axis=0)])
y_balanced = np.hstack([y, np.repeat(y_min, dup_factor)])

print("Balanced class distribution:", Counter(y_balanced))
# Now model sees equal examples of each class during training.

# 4) Split into training & testing sets
#    test_size=0.2 → 20% for testing, random_state for reproducibility
#    stratify=y_balanced → preserve class balance in both sets
X_train, X_test, y_train, y_test = train_test_split(
    X_balanced, y_balanced,
    test_size=0.2,
    random_state=42,
    stratify=y_balanced
)

# 5) Train a simple logistic regression classifier
#    LogisticRegression learns a probability that maps features → class 0 or 1.
clf = LogisticRegression()
clf.fit(X_train, y_train)

# 6) Make predictions on the unseen test set
y_pred = clf.predict(X_test)

# 7) Compute evaluation metrics
print("\nClassification Metrics:")
print(" Accuracy : ", accuracy_score(y_test, y_pred))
print(" Precision:", precision_score(y_test, y_pred))
print(" Recall   :", recall_score(y_test, y_pred))
print(" F1 Score :", f1_score(y_test, y_pred))
# - Accuracy: overall fraction correct
# - Precision: of predicted positives, how many true
# - Recall: of actual positives, how many found
# - F1: harmonic mean of precision & recall

# === Part B: Regression Example ===

# 1) Generate synthetic linear data with noise:
#    y = 3*x + noise, for x from 0 to 10
np.random.seed(0)
X_reg = np.linspace(0, 10, 50).reshape(-1,1)
y_reg = 3 * X_reg.flatten() + np.random.randn(50) * 2

# 2) Split 70% train, 30% test
Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X_reg, y_reg,
    test_size=0.3,
    random_state=1
)

# 3) Train a Linear Regression model:
#    finds best-fit line y = m*x + b by minimizing squared error.
reg = LinearRegression()
reg.fit(Xr_train, yr_train)

# 4) Predict on test set
yr_pred = reg.predict(Xr_test)

# 5) Compute regression metrics
mae = mean_absolute_error(yr_test, yr_pred)          # average |error|
mse = mean_squared_error(yr_test, yr_pred)           # average squared error
rmse = np.sqrt(mse)                                  # in original units
r2 = r2_score(yr_test, yr_pred)                      # variance explained

print("\nRegression Metrics:")
print(" MAE :", mae)
print(" MSE :", mse)
print(" RMSE:", rmse)
print(" R² :", r2)
# - MAE: average magnitude of errors
# - MSE/RMSE: penalize larger errors more
# - R²: closer to 1 means model explains more variance
