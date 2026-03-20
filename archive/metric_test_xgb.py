import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
import scipy.stats as stats
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('traffic_accidents_merged_2009_2019.csv')
numeric_cols = df.select_dtypes(include=[np.number]).columns
z_scores = np.abs(stats.zscore(df[numeric_cols].fillna(0)))
df = df[(z_scores < 3).all(axis=1)]
severity_mapping = {'Fatal': 0, 'Serious': 0, 'Slight': 1}
df['Casualty Severity'] = df['Casualty Severity'].map(severity_mapping)
df = df.dropna(subset=['Casualty Severity'])
drop_cols = ['Reference Number', 'Easting', 'Northing', 'Accident Date', 'Time (24hr)']
df = df.drop(columns=[col for col in drop_cols if col in df.columns], errors='ignore')
for col in df.select_dtypes(include=['object']).columns:
    df[col] = LabelEncoder().fit_transform(df[col].astype(str))
df = df.fillna(df.median())

X = df.drop(columns=['Casualty Severity'])
y = df['Casualty Severity'].astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Calculate ratio for scale_pos_weight
ratio = float(y_train.value_counts()[1] / y_train.value_counts()[0])

xgb = XGBClassifier(eval_metric='logloss', random_state=42, scale_pos_weight=ratio*0.2)
xgb.fit(X_train, y_train)

cm = confusion_matrix(y_test, xgb.predict(X_test))
tn, fp, fn, tp = cm.ravel()
tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
tnr = tn / (tn + fp) if (tn + fp) > 0 else 0
print(f"XGBoost TNR with weight {ratio*0.2}: {tnr}, TPR: {tpr}, Acc: {accuracy_score(y_test, xgb.predict(X_test))}")

dt = DecisionTreeClassifier(random_state=42)
rf = RandomForestClassifier(n_estimators=50, random_state=42, class_weight='balanced')
voting = VotingClassifier(estimators=[('dt', dt), ('rf', rf), ('xgb', xgb)], voting='hard')
voting.fit(X_train, y_train)

cm2 = confusion_matrix(y_test, voting.predict(X_test))
tn_v, fp_v, fn_v, tp_v = cm2.ravel()
tpr_v = tp_v / (tp_v + fn_v) if (tp_v + fn_v) > 0 else 0
tnr_v = tn_v / (tn_v + fp_v) if (tn_v + fp_v) > 0 else 0
print(f"Voting Hard TNR: {tnr_v}, TPR: {tpr_v}, Acc: {accuracy_score(y_test, voting.predict(X_test))}")

