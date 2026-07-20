import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import roc_curve, auc, classification_report

# ==========================================
# 3. Data Preprocessing
# ==========================================
print("--- Loading and Preprocessing Data ---")
# Importing the dataset
df = pd.read_csv("health_stroke_dataset.csv")

# Dropping 'id' as it has no predictive power
df = df.drop(columns=['id'])

# Separating features and target
X = df.drop(columns=['stroke'])
y = df['stroke']

# Defining categorical and numerical columns based on dataset structure
categorical_cols = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']
numerical_cols = ['age', 'avg_glucose_level', 'bmi'] 
# Note: 'hypertension' and 'heart_disease' are already binary (0/1), so they pass through.

# Preprocessing pipelines
# Handling missing values (BMI) and scaling numerical features
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Encoding categorical variables
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', drop='first'))
])

# Combining transformers
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ], remainder='passthrough') 

# Splitting the dataset into training and testing sets (80:20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

# Apply preprocessing
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# ==========================================
# 4. Model Development & Hyperparameter Tuning
# ==========================================
models = {}
predictions = {}
probabilities = {} # To store probabilities for ROC curves

print("\n--- Training Models and Tuning Hyperparameters ---\n")

# a. Probabilistic Classification Models

# 1. Logistic Regression
print("1. Logistic Regression (Probabilistic)")
# Tuning C parameter. Using class_weight='balanced' to handle typical stroke dataset imbalance.
lr_param_grid = {'C': [0.01, 0.1, 1, 10], 'penalty': ['l2'], 'solver': ['lbfgs']}
lr_grid = GridSearchCV(LogisticRegression(max_iter=1000, class_weight='balanced'), lr_param_grid, cv=5, scoring='f1')
lr_grid.fit(X_train_processed, y_train)

models['Logistic Regression'] = lr_grid.best_estimator_
predictions['Logistic Regression'] = lr_grid.predict(X_test_processed)
probabilities['Logistic Regression'] = lr_grid.predict_proba(X_test_processed)[:, 1]
print(f"Best Parameters: {lr_grid.best_params_}\n")

# 2. Naïve Bayes
print("2. Naïve Bayes (Probabilistic)")
nb_model = GaussianNB()
nb_model.fit(X_train_processed, y_train)

models['Naïve Bayes'] = nb_model
predictions['Naïve Bayes'] = nb_model.predict(X_test_processed)
probabilities['Naïve Bayes'] = nb_model.predict_proba(X_test_processed)[:, 1]
print("Best Parameters: GaussianNB does not require hyperparameter tuning in this context.\n")


# b. Non-Probabilistic Classification Models

# 3. Support Vector Machine (SVM)
print("3. Support Vector Machine (Non-Probabilistic)")
svm_param_grid = {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']}
svm_grid = GridSearchCV(SVC(class_weight='balanced'), svm_param_grid, cv=5, scoring='f1')
svm_grid.fit(X_train_processed, y_train)

models['SVM'] = svm_grid.best_estimator_
predictions['SVM'] = svm_grid.predict(X_test_processed)
print(f"Best Parameters: {svm_grid.best_params_}\n")

# 4. K-Nearest Neighbours (KNN)
print("4. K-Nearest Neighbours (Non-Probabilistic)")
knn_param_grid = {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']}
knn_grid = GridSearchCV(KNeighborsClassifier(), knn_param_grid, cv=5, scoring='f1')
knn_grid.fit(X_train_processed, y_train)

models['KNN'] = knn_grid.best_estimator_
predictions['KNN'] = knn_grid.predict(X_test_processed)
print(f"Best Parameters: {knn_grid.best_params_}\n")


# ==========================================
# 5. Model Evaluation
# ==========================================
print("--- Model Evaluation Metrics ---\n")
metrics_dict = {'Model': [], 'Accuracy': [], 'Precision': [], 'Recall': [], 'F1-Score': []}

for model_name, y_pred in predictions.items():
    metrics_dict['Model'].append(model_name)
    metrics_dict['Accuracy'].append(accuracy_score(y_test, y_pred))
    metrics_dict['Precision'].append(precision_score(y_test, y_pred, zero_division=0))
    metrics_dict['Recall'].append(recall_score(y_test, y_pred))
    metrics_dict['F1-Score'].append(f1_score(y_test, y_pred))

metrics_df = pd.DataFrame(metrics_dict)
print(metrics_df.to_string(index=False))

# Plotting ROC Curves for Probabilistic Models (Logistic Regression & Naïve Bayes)
plt.figure(figsize=(8, 5))

for model_name in ['Logistic Regression', 'Naïve Bayes']:
    y_prob = probabilities[model_name]
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.3f})')

plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) - Probabilistic Models')
plt.legend(loc="lower right")
plt.grid(True)
plt.show()

