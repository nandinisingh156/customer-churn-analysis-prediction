#load basic inspection 
import pandas as pd

df = pd.read_excel(r'C:\Users\asus\Desktop\churn data.xlsx')

print(df.shape)
print(df.info())
print(df.describe())
print(df.isnull().sum())

#data cleaning
# Convert TotalCharges to numeric
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Handle missing values
df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

# Drop ID column
df.drop('customerID', axis=1, inplace=True)

# Convert target to binary
df['Churn'] = df['Churn'].map({'Yes':1, 'No':0})

#target distribution
import seaborn as sns
import matplotlib.pyplot as plt

sns.countplot(x='Churn', data=df)
plt.title("Churn Distribution")
plt.show()

#numerical feature 
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
for col in num_cols:
    sns.histplot(df[col], kde=True)
    plt.title(f"{col} Distribution")
    plt.show()

#churn v/s numerical
    import seaborn as sns
import matplotlib.pyplot as plt

num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']

for col in num_cols:
    sns.boxplot(x='Churn', y=col, data=df)
    plt.title(f'{col} vs Churn')
    plt.show()

#categorical variables
cat_cols = df.select_dtypes(include='object').columns

for col in cat_cols:
    plt.figure(figsize=(6,3))
    sns.countplot(x=col, hue='Churn', data=df)
    plt.xticks(rotation=45)
    plt.show()

#correlation
import numpy as np

corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.show()

#feature engineering
# One-hot encoding
df = pd.get_dummies(df, drop_first=True)

#train test split
from sklearn.model_selection import train_test_split

X = df.drop('Churn', axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

#model building


#random forest
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=100)
rf.fit(X_train, y_train)

#model evaluation
#predictions
y_pred = rf.predict(X_test)

#confusion matrix
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()

#classification report
from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred))

#ROC-AUC curve
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt

y_prob = rf.predict_proba(X_test)[:,1]

fpr, tpr, _ = roc_curve(y_test, y_prob)

plt.plot(fpr, tpr)
plt.plot([0,1],[0,1],'--')
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.show()

print("AUC:", roc_auc_score(y_test, y_prob))

#cross validation
from sklearn.model_selection import cross_val_score

scores = cross_val_score(rf, X, y, cv=5, scoring='accuracy')
print("CV Accuracy:", scores.mean())

#feature imporatance  SMOTE
importances = rf.feature_importances_
feat_imp = pd.Series(importances, index=X.columns)
feat_imp.sort_values(ascending=False).head(10).plot(kind='bar')
plt.show()

#xgboost
import xgboost as xgb
from sklearn.metrics import classification_report, roc_auc_score

xgb_model = xgb.XGBClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

xgb_model.fit(X_train, y_train)

# Predictions
y_pred_xgb = xgb_model.predict(X_test)
y_prob_xgb = xgb_model.predict_proba(X_test)[:,1]

# Evaluation
print("XGBoost Classifier Evaluation")
print(classification_report(y_test, y_pred_xgb))
print("AUC:", roc_auc_score(y_test, y_prob_xgb))

# feature importance
import matplotlib.pyplot as plt
xgb.plot_importance(xgb_model)
plt.show()

#cohort analysis
import pandas as pd

# Create tenure groups (cohorts)
df['tenure_group'] = pd.cut(df['tenure'],
                           bins=[0,12,24,36,48,60,72],
                           labels=['0-1yr','1-2yr','2-3yr','3-4yr','4-5yr','5-6yr'])

# Cohort table
cohort = df.groupby(['tenure_group', 'Churn']).size().unstack()

# Convert to percentage
cohort_pct = cohort.div(cohort.sum(axis=1), axis=0)
print(cohort_pct)

#cohort heatmap
import seaborn as sns
import matplotlib.pyplot as plt

sns.heatmap(cohort_pct, annot=True, cmap='coolwarm')
plt.title("Cohort Analysis (Tenure vs Churn)")
plt.show()

#parameter comparison table
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

models = {
    "RandomForest": rf,
    "XGBoost": xgb_model
}

results = []

for name, m in models.items():
    y_pred = m.predict(X_test)
    y_prob = m.predict_proba(X_test)[:,1]

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-score": f1_score(y_test, y_pred),
        "AUC": roc_auc_score(y_test, y_prob)
    })

results_df = pd.DataFrame(results)
print(results_df)

#visualisation of comparison
results_df.set_index("Model").plot(kind='bar')
plt.title("Model Comparison")
plt.xticks(rotation=0)
plt.show()

#3D multivariate visualisation
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

x = df['tenure']
y = df['MonthlyCharges']
z = df['TotalCharges']
c = df['Churn']

scatter = ax.scatter(x, y, z, c=c)

ax.set_xlabel('Tenure')
ax.set_ylabel('MonthlyCharges')
ax.set_zlabel('TotalCharges')

plt.title("3D Multivariate Visualization")
plt.show()

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

colors = ['blue' if i==0 else 'red' for i in df['Churn']]

ax.scatter(df['tenure'], df['MonthlyCharges'], df['TotalCharges'], c=colors)

plt.show()

#hypermeter tuning
from sklearn.model_selection import GridSearchCV

param_grid = {
    'max_depth': [3,5,7],
    'learning_rate': [0.01, 0.05, 0.1],
    'n_estimators': [100, 200]
}

grid = GridSearchCV(xgb.XGBClassifier(), param_grid, cv=3, scoring='roc_auc')
grid.fit(X_train, y_train)

print("Best Params:", grid.best_params_)

predictions_df = pd.DataFrame({
    'Actual_Churn': y_test,
    'Predicted_Churn': y_pred
})

predictions_df.to_csv('output/churn_predictions.csv', index=False)

import matplotlib.pyplot as plt
import seaborn as sns

sns.countplot(x='Churn', data=df)
plt.title('Customer Churn Distribution')
plt.savefig('screenshots/dashboard.png')
plt.show()

fig, axes = plt.subplots(2, 2, figsize=(12,8))

sns.countplot(x='Churn', data=df, ax=axes[0,0])

sns.histplot(df['MonthlyCharges'], ax=axes[0,1])

sns.histplot(df['tenure'], ax=axes[1,0])

sns.boxplot(x='Churn', y='MonthlyCharges', data=df, ax=axes[1,1])

plt.tight_layout()

plt.savefig('screenshots/dashboard.png')
plt.show()
