#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np

df = pd.read_csv("traffic_accidents_merged_2009_2019.csv")
df.shape


# In[5]:


df.shape
df.columns
df.head()


# In[7]:


df.duplicated().sum()


# In[9]:


df = df.drop_duplicates()
df.shape


# In[11]:


df['Accident Date'].str[:4].unique()


# In[13]:


df['Casualty Severity'].value_counts()


# In[15]:


df['Accident Date'] = pd.to_datetime(df['Accident Date'], errors='coerce')
df['Year'] = df['Accident Date'].dt.year

df['Year'].unique()


# In[17]:


df.drop(columns=['Accident Date', 'Year'], errors='ignore', inplace=True)


# In[19]:


df['Target'] = df['Casualty Severity'].map({
    'Fatal': 0,
    'Serious': 0,
    'Slight': 1
})

df['Target'].value_counts()


# In[21]:


df.drop(columns=['Casualty Severity'], inplace=True)


# In[23]:


df.shape


# In[25]:


df.columns


# In[27]:


df['Road_Surface_Sampled'] = df['Road Surface'].apply(
    lambda x: 1 if str(x).strip().lower() == 'dry' else 0
)


# In[29]:


df['Lighting_Sampled'] = df['Lighting Conditions'].apply(
    lambda x: 1 if 'daylight' in str(x).lower() else 0
)


# In[31]:


def simplify_weather(x):
    x = str(x).lower()
    if 'fine' in x:
        return 1
    elif 'rain' in x:
        return 2
    elif 'snow' in x:
        return 3
    else:
        return 4

df['Weather_Sampled'] = df['Weather Conditions'].apply(simplify_weather)


# In[33]:


def simplify_vehicle(x):
    x = str(x).lower()
    if 'cycle' in x or 'motorcycle' in x:
        return 1
    elif 'car' in x or 'taxi' in x:
        return 2
    else:
        return 3

df['Vehicle_Sampled'] = df['Type of Vehicle'].apply(simplify_vehicle)


# In[35]:


df.drop(columns=[
    'Road Surface',
    'Lighting Conditions',
    'Weather Conditions',
    'Type of Vehicle'
], inplace=True)


# In[37]:


df.head()
df.shape


# In[39]:


df.columns


# In[41]:


# Define numerical columns for outlier detection
numerical_cols = [
    'Easting',
    'Northing',
    'Number of Vehicles',
    'Time (24hr)',
    'Age of Casualty'
]


# In[43]:


from scipy import stats
import numpy as np

# Step 1: Force numeric type
df[numerical_cols] = df[numerical_cols].apply(pd.to_numeric, errors='coerce')

# Step 2: Compute z-score safely
z_scores = np.abs(stats.zscore(df[numerical_cols], nan_policy='omit'))

# Step 3: Keep rows where all z < 3
df_clean = df[(z_scores < 3).all(axis=1)]

df_clean.shape


# In[44]:


df_clean.head()


# In[47]:


df_clean = df[(z_scores < 3).all(axis=1)].copy()


# In[49]:


from sklearn.preprocessing import LabelEncoder

categorical_cols = [
    '1st Road Class',
    'Casualty Class',
    'Sex of Casualty'
]

for col in categorical_cols:
    le = LabelEncoder()
    df_clean.loc[:, col] = le.fit_transform(df_clean[col].astype(str))


# In[51]:


X = df_clean.drop(columns=['Target'])
y = df_clean['Target']

print(X.shape)
print(y.shape)


# In[53]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    stratify=y,
    random_state=42
)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)


# In[55]:


print("Training distribution:")
print(y_train.value_counts())

print("\nTesting distribution:")
print(y_test.value_counts())


# In[57]:


print("\nTraining %:")
print(y_train.value_counts(normalize=True))

print("\nTesting %:")
print(y_test.value_counts(normalize=True))


# In[59]:


df_clean = df_clean.drop(columns=['Reference Number'])


# In[61]:


from sklearn.preprocessing import LabelEncoder

categorical_cols = [
    '1st Road Class',
    'Casualty Class',
    'Sex of Casualty'
]

for col in categorical_cols:
    le = LabelEncoder()
    df_clean[col] = le.fit_transform(df_clean[col].astype(str))


# In[63]:


X = df_clean.drop(columns=['Target'])
y = df_clean['Target']


# In[65]:


X.dtypes


# In[67]:


X = df_clean.drop(columns=['Target'])
y = df_clean['Target']


# In[69]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    stratify=y,
    random_state=42
)


# In[71]:


print(X_train.dtypes)


# In[107]:


from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

lr = LogisticRegression(max_iter=1000, random_state=42)

lr.fit(X_train_scaled, y_train)

y_pred_lr = lr.predict(X_test_scaled)

cm = confusion_matrix(y_test, y_pred_lr)
TN, FP, FN, TP = cm.ravel()

accuracy = accuracy_score(y_test, y_pred_lr)
precision = precision_score(y_test, y_pred_lr)
recall = recall_score(y_test, y_pred_lr)

TPR = TP / (TP + FN)
TNR = TN / (TN + FP)

print("Logistic Regression Results")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("TPR:", round(TPR, 4))
print("TNR:", round(TNR, 4))
print("Confusion Matrix:\n", cm)


# In[109]:


from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

gnb = GaussianNB()

gnb.fit(X_train_scaled, y_train)

y_pred_gnb = gnb.predict(X_test_scaled)

cm = confusion_matrix(y_test, y_pred_gnb)
TN, FP, FN, TP = cm.ravel()

accuracy = accuracy_score(y_test, y_pred_gnb)
precision = precision_score(y_test, y_pred_gnb)
recall = recall_score(y_test, y_pred_gnb)

TPR = TP / (TP + FN)
TNR = TN / (TN + FP)

print("GaussianNB Results")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("TPR:", round(TPR, 4))
print("TNR:", round(TNR, 4))
print("Confusion Matrix:\n", cm)


# In[111]:


from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

knn = KNeighborsClassifier(n_neighbors=5)

knn.fit(X_train_scaled, y_train)

y_pred_knn = knn.predict(X_test_scaled)

cm = confusion_matrix(y_test, y_pred_knn)
TN, FP, FN, TP = cm.ravel()

accuracy = accuracy_score(y_test, y_pred_knn)
precision = precision_score(y_test, y_pred_knn)
recall = recall_score(y_test, y_pred_knn)

TPR = TP / (TP + FN)
TNR = TN / (TN + FP)

print("KNN Results")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("TPR:", round(TPR, 4))
print("TNR:", round(TNR, 4))
print("Confusion Matrix:\n", cm)


# In[113]:


from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

ada = AdaBoostClassifier(
    random_state=42
)

ada.fit(X_train, y_train)

y_pred_ada = ada.predict(X_test)

cm = confusion_matrix(y_test, y_pred_ada)
TN, FP, FN, TP = cm.ravel()

accuracy = accuracy_score(y_test, y_pred_ada)
precision = precision_score(y_test, y_pred_ada)
recall = recall_score(y_test, y_pred_ada)

TPR = TP / (TP + FN)
TNR = TN / (TN + FP)

print("AdaBoost Results")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("TPR:", round(TPR, 4))
print("TNR:", round(TNR, 4))
print("Confusion Matrix:\n", cm)


# In[115]:


from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

dt = DecisionTreeClassifier(random_state=42)

dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)

cm = confusion_matrix(y_test, y_pred_dt)
TN, FP, FN, TP = cm.ravel()

accuracy = accuracy_score(y_test, y_pred_dt)
precision = precision_score(y_test, y_pred_dt)
recall = recall_score(y_test, y_pred_dt)

TPR = TP / (TP + FN)
TNR = TN / (TN + FP)

print("Decision Tree Results")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("TPR:", round(TPR, 4))
print("TNR:", round(TNR, 4))
print("Confusion Matrix:\n", cm)


# In[117]:


from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

# Initialize
rf = RandomForestClassifier(random_state=42)

# Train
rf.fit(X_train, y_train)

# Predict
y_pred_rf = rf.predict(X_test)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred_rf)
TN, FP, FN, TP = cm.ravel()

# Metrics
accuracy = accuracy_score(y_test, y_pred_rf)
precision = precision_score(y_test, y_pred_rf)
recall = recall_score(y_test, y_pred_rf)

TPR = TP / (TP + FN)
TNR = TN / (TN + FP)

print("Random Forest Results")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("TPR:", round(TPR, 4))
print("TNR:", round(TNR, 4))
print("Confusion Matrix:\n", cm)


# In[121]:


from imblearn.ensemble import BalancedRandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

brf = BalancedRandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42
)

brf.fit(X_train, y_train)

y_pred_brf = brf.predict(X_test)

cm = confusion_matrix(y_test, y_pred_brf)
TN, FP, FN, TP = cm.ravel()

accuracy = accuracy_score(y_test, y_pred_brf)
precision = precision_score(y_test, y_pred_brf)
recall = recall_score(y_test, y_pred_brf)

TPR = TP / (TP + FN)
TNR = TN / (TN + FP)

print("Balanced Random Forest (Controlled Depth) Results")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("TPR:", round(TPR, 4))
print("TNR:", round(TNR, 4))
print("Confusion Matrix:\n", cm)


# In[123]:


from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

xgb = XGBClassifier(
    objective='binary:logistic',
    eval_metric='logloss',
    random_state=42,
    use_label_encoder=False
)

xgb.fit(X_train, y_train)

y_pred_xgb = xgb.predict(X_test)

cm = confusion_matrix(y_test, y_pred_xgb)
TN, FP, FN, TP = cm.ravel()

accuracy = accuracy_score(y_test, y_pred_xgb)
precision = precision_score(y_test, y_pred_xgb)
recall = recall_score(y_test, y_pred_xgb)

TPR = TP / (TP + FN)
TNR = TN / (TN + FP)

print("XGBoost Results")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("TPR:", round(TPR, 4))
print("TNR:", round(TNR, 4))
print("Confusion Matrix:\n", cm)


# In[125]:


from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

lgbm = LGBMClassifier(
    random_state=42
)

lgbm.fit(X_train, y_train)

y_pred_lgbm = lgbm.predict(X_test)

cm = confusion_matrix(y_test, y_pred_lgbm)
TN, FP, FN, TP = cm.ravel()

accuracy = accuracy_score(y_test, y_pred_lgbm)
precision = precision_score(y_test, y_pred_lgbm)
recall = recall_score(y_test, y_pred_lgbm)

TPR = TP / (TP + FN)
TNR = TN / (TN + FP)

print("LightGBM Results")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("TPR:", round(TPR, 4))
print("TNR:", round(TNR, 4))
print("Confusion Matrix:\n", cm)


# In[127]:


from sklearn.tree import DecisionTreeClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
from xgboost import XGBClassifier
from sklearn.ensemble import VotingClassifier

dt = DecisionTreeClassifier(random_state=42)

brf = BalancedRandomForestClassifier(
    random_state=42
)

xgb = XGBClassifier(
    objective='binary:logistic',
    eval_metric='logloss',
    random_state=42
)

hard_voting = VotingClassifier(
    estimators=[
        ('dt', dt),
        ('brf', brf),
        ('xgb', xgb)
    ],
    voting='hard'
)

hard_voting.fit(X_train, y_train)

y_pred_hard = hard_voting.predict(X_test)

from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

cm = confusion_matrix(y_test, y_pred_hard)
TN, FP, FN, TP = cm.ravel()

accuracy = accuracy_score(y_test, y_pred_hard)
precision = precision_score(y_test, y_pred_hard)
recall = recall_score(y_test, y_pred_hard)

TPR = TP/(TP+FN)
TNR = TN/(TN+FP)

print("Hard Voting Results")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("TPR:", round(TPR, 4))
print("TNR:", round(TNR, 4))
print("Confusion Matrix:\n", cm)


# In[129]:


from sklearn.tree import DecisionTreeClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
from xgboost import XGBClassifier
from sklearn.ensemble import VotingClassifier

dt = DecisionTreeClassifier(random_state=42)

brf = BalancedRandomForestClassifier(
    random_state=42
)

xgb = XGBClassifier(
    objective='binary:logistic',
    eval_metric='logloss',
    random_state=42
)

voting_soft = VotingClassifier(
    estimators=[
        ('dt', dt),
        ('brf', brf),
        ('xgb', xgb)
    ],
    voting='soft'
)

voting_soft.fit(X_train, y_train)

y_pred_vs = voting_soft.predict(X_test)

from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

cm = confusion_matrix(y_test, y_pred_vs)
TN, FP, FN, TP = cm.ravel()

accuracy = accuracy_score(y_test, y_pred_vs)
precision = precision_score(y_test, y_pred_vs)
recall = recall_score(y_test, y_pred_vs)

TPR = TP/(TP+FN)
TNR = TN/(TN+FP)

print("Soft Voting Results")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("TPR:", round(TPR, 4))
print("TNR:", round(TNR, 4))
print("Confusion Matrix:\n", cm)


# In[131]:


from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression

dt = DecisionTreeClassifier(random_state=42)

brf = BalancedRandomForestClassifier(
    random_state=42
)

xgb = XGBClassifier(
    objective='binary:logistic',
    eval_metric='logloss',
    random_state=42
)

stacking = StackingClassifier(
    estimators=[
        ('dt', dt),
        ('brf', brf),
        ('xgb', xgb)
    ],
    final_estimator=LogisticRegression(),
    cv=5
)

stacking.fit(X_train, y_train)

y_pred_stack = stacking.predict(X_test)

from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

cm = confusion_matrix(y_test, y_pred_stack)
TN, FP, FN, TP = cm.ravel()

accuracy = accuracy_score(y_test, y_pred_stack)
precision = precision_score(y_test, y_pred_stack)
recall = recall_score(y_test, y_pred_stack)

TPR = TP/(TP+FN)
TNR = TN/(TN+FP)

print("Stacking Results")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("TPR:", round(TPR, 4))
print("TNR:", round(TNR, 4))
print("Confusion Matrix:\n", cm)


# In[99]:


# --- ADDED FOR AUDIT DEFENSIBILITY ---

# 2.4 Feature Importance Analysis
print("\n--- Feature Importance Analysis ---")
brf.fit(X_train, y_train)
importances = brf.feature_importances_
feature_names = X.columns
feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)
print("Feature Importances:\n", feat_imp)

# Identify the 4 least important features
bottom_4_features = feat_imp.tail(4).index.tolist()
print(f"\nThe 4 least important features verified mathematically are: {bottom_4_features}")

# Removing them to prove it doesn't hurt accuracy
X_train_reduced = X_train.drop(columns=bottom_4_features)
X_test_reduced = X_test.drop(columns=bottom_4_features)

print("\nRe-evaluating Hard Voting without the 4 least important features:")
hard_voting.fit(X_train_reduced, y_train)
y_pred_hv_reduced = hard_voting.predict(X_test_reduced)
cm_reduced = confusion_matrix(y_test, y_pred_hv_reduced)
acc_reduced = accuracy_score(y_test, y_pred_hv_reduced)
TN_r, FP_r, FN_r, TP_r = cm_reduced.ravel()
tnr_reduced = TN_r / (TN_r + FP_r)
print(f"Accuracy (Reduced): {acc_reduced:.4f}")
print(f"TNR (Reduced): {tnr_reduced:.4f}")


# 2.2 Stratified K-Fold Cross Validation
print("\n--- 5-Fold Stratified Cross Validation ---")
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer

def tnr_score(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        TN, FP, FN, TP = cm.ravel()
        return TN / (TN + FP)
    return 0.0

scoring = {'accuracy': 'accuracy', 'tnr': make_scorer(tnr_score)}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in [("Hard Voting", hard_voting), ("Soft Voting", voting_soft), ("Stacking", stacking)]:
    print(f"Evaluating {name} with 5-Fold CV...")
    cv_results = cross_validate(model, X, y, cv=skf, scoring=scoring, n_jobs=1)
    
    mean_acc = cv_results['test_accuracy'].mean()
    std_acc = cv_results['test_accuracy'].std()
    mean_tnr = cv_results['test_tnr'].mean()
    std_tnr = cv_results['test_tnr'].std()
    
    print(f"{name} 5-Fold Accuracy: {mean_acc:.4f} +/- {std_acc:.4f}")
    print(f"{name} 5-Fold TNR: {mean_tnr:.4f} +/- {std_tnr:.4f}\n")

# -------------------------------------

df_clean.to_csv("cleaned_dataset.csv", index=False)

# In[137]:


import pandas as pd

results = {
    "Logistic Regression": [0.8747, 0.8763, 0.9979, 0.9979, 0.0022],
    "GaussianNB": [0.8752, 0.8768, 0.9977, 0.9977, 0.0076],
    "KNN": [0.8592, 0.8825, 0.9683, 0.9683, 0.0867],
    "Random Forest": [0.8731, 0.8825, 0.9865, 0.9865, 0.0693],
    "Decision Tree": [0.8066, 0.8949, 0.8830, 0.8830, 0.2654],
    "AdaBoost": [0.8718, 0.8781, 0.9914, 0.9914, 0.0249],
    "CNN": [0.8764, 0.8783, 0.9971, 0.9971, 0.0217],
    "CNN-LSTM": [0.8763, 0.8763, 1.0000, 1.0000, 0.0000],
    "Balanced RF": [0.6618, 0.9506, 0.6477, 0.6477, 0.7616],
    "XGBoost": [0.8635, 0.8833, 0.9728, 0.9728, 0.0899],
    "LightGBM": [0.8740, 0.8798, 0.9917, 0.9917, 0.0401],

    "Hard Voting": [0.8224, 0.8977, 0.8998, 0.8998, 0.2741],
    "Soft Voting": [0.8225, 0.8956, 0.9027, 0.9027, 0.2546],
    "Stacking": [0.8767, 0.8773, 0.9989, 0.9989, 0.0108]

}

results_df = pd.DataFrame(
    results,
    index=["Accuracy", "Precision", "Recall", "TPR", "TNR"]
).T

results_df = results_df.round(4)

results_df


# In[ ]:


ordered_models = [
    "Logistic Regression",
    "GaussianNB",
    "KNN",
    "Random Forest",
    "Decision Tree",
    "AdaBoost",
    "CNN",
    "CNN-LSTM",
    "Balanced RF",
    "XGBoost",
    "LightGBM",
    "Hard Voting",
    "Soft Voting",
    "Stacking"
]

results_df_ordered = results_df.loc[ordered_models]


# In[ ]:


import matplotlib.pyplot as plt

plt.figure(figsize=(12,6))
plt.bar(results_df_ordered.index, results_df_ordered["Accuracy"])
plt.xticks(rotation=60)
plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.tight_layout()
plt.show()


# In[ ]:


plt.figure(figsize=(12,6))
plt.bar(results_df_ordered.index, results_df_ordered["TPR"])
plt.xticks(rotation=60)
plt.ylabel("True Positive Rate (Recall)")
plt.title("Model Recall Comparison")
plt.tight_layout()
plt.show()


# In[ ]:


plt.figure(figsize=(12,6))
plt.bar(results_df_ordered.index, results_df_ordered["TNR"])
plt.xticks(rotation=60)
plt.ylabel("True Negative Rate")
plt.title("Severe Case Detection (TNR) Comparison")
plt.tight_layout()
plt.show()


# In[ ]:


plt.figure(figsize=(8,6))

plt.scatter(results_df_ordered["Accuracy"], 
            results_df_ordered["TNR"])

for i, model in enumerate(results_df_ordered.index):
    plt.text(results_df_ordered["Accuracy"][i],
             results_df_ordered["TNR"][i],
             model,
             fontsize=8)

plt.xlabel("Accuracy")
plt.ylabel("TNR (Severe Detection)")
plt.title("Accuracy vs Severe Detection Trade-off")
plt.show()


# In[ ]:


ensemble_models = ["Hard Voting", "Soft Voting", "Stacking"]

plt.figure(figsize=(6,4))
plt.bar(ensemble_models, results_df.loc[ensemble_models]["TNR"])
plt.title("Ensemble Severe Detection Comparison")
plt.ylabel("TNR")
plt.show()


# In[ ]:




