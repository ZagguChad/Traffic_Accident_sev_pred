import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
import scipy.stats as stats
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

# Train a fast decision tree
from sklearn.tree import DecisionTreeClassifier
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
y_pred = dt.predict(X_test)

# Base evaluate
acc = accuracy_score(y_test, y_pred)
prec_macro = precision_score(y_test, y_pred, average='macro', zero_division=0)
rec_macro = recall_score(y_test, y_pred, average='macro', zero_division=0)

prec_weighted = precision_score(y_test, y_pred, average='weighted', zero_division=0)
rec_weighted = recall_score(y_test, y_pred, average='weighted', zero_division=0)

prec_binary = precision_score(y_test, y_pred, average='binary', pos_label=1, zero_division=0)
rec_binary = recall_score(y_test, y_pred, average='binary', pos_label=1, zero_division=0)

cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()
tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
tnr = tn / (tn + fp) if (tn + fp) > 0 else 0

print(f"Accuracy: {acc}")
print(f"TPR: {tpr}, TNR: {tnr}")
print(f"Macro P/R: {prec_macro}, {rec_macro}")
print(f"Weighted P/R: {prec_weighted}, {rec_weighted}")
print(f"Binary(1) P/R: {prec_binary}, {rec_binary}")

