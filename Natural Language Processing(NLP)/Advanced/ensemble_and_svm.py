# Loads a real dataset (Iris), splits it, then trains and compares:
#  - Support Vector Machine (linear SVM)
#  - Decision Tree
#  - Random Forest (bagging)
#  - AdaBoost (boosting)
# Prints out each model’s test accuracy.

# --- Imports ---
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC                          # Support Vector Classifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import accuracy_score

# 1) Load Iris dataset:
#    - data: 150 samples, 4 features (sepal/petal length & width)
#    - target: 3 classes of iris flower (0,1,2)
iris = load_iris()
X, y = iris.data, iris.target

# 2) Split into train/test:
#    test_size=0.25 → 25% for testing
#    stratify=y → keep class proportions same in both sets
#    random_state ensures same split each run
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=0,
    stratify=y
)

# 3) Define models with simple default parameters:
models = {
    "SVM (linear)": SVC(kernel="linear", random_state=0),
    # kernel="linear" → straight-line decision boundary
    "Decision Tree": DecisionTreeClassifier(
        max_depth=3,          # limit tree depth to avoid overfitting
        random_state=0
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=50,      # number of trees in the forest
        random_state=0
    ),
    "AdaBoost": AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1),
        # estimator=… replaces base_estimator; depth=1 → decision stump
        n_estimators=50,      # how many stumps to combine
        learning_rate=1.0,    # how much each stump contributes
        random_state=0
    )
}

# 4) Train each model, predict, and report accuracy
print("Model comparison on Iris (accuracy):")
for name, model in models.items():
    model.fit(X_train, y_train)           # train on the training set
    preds = model.predict(X_test)         # predict on the test set
    acc = accuracy_score(y_test, preds)   # compute fraction correct
    print(f"  {name:15s}: {acc:.2f}")

# Interpretation:
# - SVM finds a max-margin hyperplane (straight line in 4D) to separate classes.
# - Decision Tree splits on feature thresholds (if-else rules).
# - Random Forest averages many trees built on random subsets (bagging + feature randomness).
# - AdaBoost sequentially adds small trees to correct previous errors (boosting).
