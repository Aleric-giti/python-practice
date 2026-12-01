# New Python file

# Classification Models for Iris Species Prediction

# This script implements, trains, and evaluates six classifiers
# on the Iris dataset: Decision Tree, a manual Rule-Based
# classifier, Gaussian Naïve Bayes, Logistic Regression,
# K-Nearest Neighbors, and a Linear Support Vector Machine.

# Import core libraries for data handling and model building
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

# Import the six classifiers used in this assignment
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

# Import evaluation metrics: confusion matrix, classification
# report (which includes precision, recall, and F1-score),
# and overall accuracy
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# Import StandardScaler because distance-based models (KNN, SVM)
# and Logistic Regression benefit from feature standardisation
from sklearn.preprocessing import StandardScaler


# 1) Data Generation and Preparation

# Load the Iris dataset: 150 samples, 4 features, 3 classes
iris = load_iris()

# Separate the feature matrix (X) from the target labels (y)
X, y = iris.data, iris.target

# Confirm the shape of the data and the class distribution
# (Each class should contain 50 samples)
print("Shape:", X.shape, "| Classes:", np.bincount(y))

# Split the data into 70 % training and 30 % testing sets.
# stratify=y ensures that each class is represented proportionally
# in both the training and testing subsets.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Standardise features for distance-based and optimisation-based
# models. The scaler is fitted only on the training set to avoid
# data leakage, then applied to both training and testing sets.
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)   # fit + transform training data
X_test_sc  = scaler.transform(X_test)        # transform test data using training statistics

# Helper function to train and evaluate a model
def evaluate(name, model, X_tr, X_te, y_tr, y_te):
    """
    Fit 'model' on training data, predict on test data,
    and print the confusion matrix, classification report
    (precision, recall, F1-score per class), and accuracy.
    """
    model.fit(X_tr, y_tr)                   # train the model
    y_pred = model.predict(X_te)            # generate predictions on the test set

    print(f"\n===== {name} =====")
    # Confusion matrix: rows = true labels, columns = predicted labels
    print("Confusion Matrix:\n", confusion_matrix(y_te, y_pred))
    # Classification report: per-class precision, recall, F1-score
    print(classification_report(y_te, y_pred, target_names=iris.target_names))
    # Overall accuracy on the test set
    print("Accuracy:", accuracy_score(y_te, y_pred))


# 2A) Rule-Based and Probabilistic Models

# --- Decision Tree ---
# A decision tree recursively splits the feature space.
# random_state is fixed for reproducibility.
evaluate("Decision Tree",
         DecisionTreeClassifier(random_state=42),
         X_train, X_test, y_train, y_test)

# --- Rule-Based Classifier (manual if-else rules) ---
# These thresholds are derived from inspecting the training data.
# Petal length (index 2) is used because it is highly discriminative
# for the Iris dataset.
def rule_based(X):
    """
    Classify each sample using hand-crafted if-else rules on
    petal length (cm):
      < 2.5          -> Setosa     (class 0)
      2.5 to < 4.9   -> Versicolor (class 1)
      >= 4.9         -> Virginica  (class 2)
    """
    preds = []
    for s in X:
        pl = s[2]                           # petal length is the third feature
        preds.append(0 if pl < 2.5 else 1 if pl < 4.9 else 2)
    return np.array(preds)

# Apply the rule-based classifier to the test set
y_rb = rule_based(X_test)

print("\n===== Rule-Based Classifier =====")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_rb))
print(classification_report(y_test, y_rb, target_names=iris.target_names))

# --- Naïve Bayes ---
# GaussianNB assumes that features within each class follow a
# Gaussian distribution and are conditionally independent.
evaluate("Naïve Bayes",
         GaussianNB(),
         X_train, X_test, y_train, y_test)


# 2B) Distance and Optimization-Based Models


# --- Logistic Regression ---
# max_iter is increased to ensure convergence on the scaled data.
evaluate("Logistic Regression",
         LogisticRegression(max_iter=200, random_state=42),
         X_train_sc, X_test_sc, y_train, y_test)

# --- K-Nearest Neighbors (k = 5) ---
# KNN is distance-based, so the scaled features are used.
evaluate("KNN (k=5)",
         KNeighborsClassifier(n_neighbors=5),
         X_train_sc, X_test_sc, y_train, y_test)

# --- Support Vector Machine (Linear Kernel) ---
# A linear SVM finds the maximum-margin hyperplane.
evaluate("SVM (Linear)",
         SVC(kernel="linear", random_state=42),
         X_train_sc, X_test_sc, y_train, y_test)