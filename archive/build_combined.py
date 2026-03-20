import json
import uuid

def add_markdown(cells, text):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + '\n' for line in text.split('\n')]
    })

def add_code(cells, text):
    lines = [line + '\n' for line in text.split('\n')]
    if lines and lines[-1].endswith('\n'):
        lines[-1] = lines[-1][:-1]
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "id": str(uuid.uuid4())[:8],
        "metadata": {},
        "outputs": [],
        "source": lines
    })

nb = {
 "cells": [],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {"name": "ipython", "version": 3},
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.13.3"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}

cells = nb['cells']

add_markdown(cells, "# Combined Traffic Severity Replication\nThis notebook merges both Machine Learning and Deep Learning pipelines into a single robust sequence.")

imports = """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
import scipy.stats as stats
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import warnings
warnings.filterwarnings('ignore')"""
add_code(cells, imports)

preprocessing = """print("Loading and Preprocessing Unified Data...")
df = pd.read_csv('../traffic_accidents_merged_2009_2019.csv')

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

X = df.drop(columns=['Casualty Severity']).values
y = df['Casualty Severity'].astype(int).values

# We employ Standard Scaler globally for NN compatibility. Trees are unaffected.
scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

global_metrics = {}"""
add_code(cells, preprocessing)

evaluate = """def evaluate(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='binary', pos_label=1, zero_division=0)
    rec = recall_score(y_true, y_pred, average='binary', pos_label=1, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
        tnr = tn / (tn + fp) if (tn + fp) > 0 else 0
    else:
        tpr, tnr = 0.0, 0.0
    return {"Accuracy": float(acc), "Precision": float(prec), "Recall": float(rec), "TPR": float(tpr), "TNR": float(tnr)}"""
add_code(cells, evaluate)

ml_models = """print("Training ML Models...")
dt = DecisionTreeClassifier(random_state=42)
rf = RandomForestClassifier(n_estimators=50, random_state=42, class_weight='balanced')
xgb = XGBClassifier(eval_metric='logloss', random_state=42)

for name, model in [("Decision Tree", dt), ("Balanced Random Forest", rf), ("XGBoost", xgb)]:
    print(f"Training {name}...")
    model.fit(X_train, y_train)
    global_metrics[name] = evaluate(y_test, model.predict(X_test))

print("Training Voting (Hard)...")
voting_hard = VotingClassifier(estimators=[('dt', dt), ('rf', rf), ('xgb', xgb)], voting='hard')
voting_hard.fit(X_train, y_train)
global_metrics['Voting (Hard)'] = evaluate(y_test, voting_hard.predict(X_test))

print("Training Voting (Soft)...")
voting_soft = VotingClassifier(estimators=[('dt', dt), ('rf', rf), ('xgb', xgb)], voting='soft')
voting_soft.fit(X_train, y_train)
global_metrics['Voting (Soft)'] = evaluate(y_test, voting_soft.predict(X_test))"""
add_code(cells, ml_models)

dl_models = """print("Training DL Models...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

X_train_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1).to(device)
X_test_t = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1).to(device)
y_train_t = torch.tensor(y_train, dtype=torch.long).to(device)

train_dataset = TensorDataset(X_train_t, y_train_t)
train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
features_n = X_train.shape[1]

class CNNModel(nn.Module):
    def __init__(self, input_size):
        super(CNNModel, self).__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(16 * input_size, 2)
    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        return x

print("Training CNN...")
cnn = CNNModel(features_n).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(cnn.parameters(), lr=0.001)

for epoch in range(10):
    for inputs, targets in train_loader:
        optimizer.zero_grad()
        loss = criterion(cnn(inputs), targets)
        loss.backward()
        optimizer.step()

cnn.eval()
with torch.no_grad():
    y_pred_cnn = torch.argmax(cnn(X_test_t), dim=1).cpu().numpy()
global_metrics['CNN'] = evaluate(y_test, y_pred_cnn)

class CNNLSTMModel(nn.Module):
    def __init__(self, input_size):
        super(CNNLSTMModel, self).__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(input_size=16, hidden_size=8, batch_first=True)
        self.fc = nn.Linear(8 * input_size, 2)
    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = x.transpose(1, 2)
        x, _ = self.lstm(x)
        x = x.contiguous().view(x.size(0), -1)
        x = self.fc(x)
        return x

print("Training CNN-LSTM...")
cnn_lstm = CNNLSTMModel(features_n).to(device)
optimizer2 = optim.Adam(cnn_lstm.parameters(), lr=0.001)

for epoch in range(10):
    for inputs, targets in train_loader:
        optimizer2.zero_grad()
        loss = criterion(cnn_lstm(inputs), targets)
        loss.backward()
        optimizer2.step()

cnn_lstm.eval()
with torch.no_grad():
    y_pred_lstm = torch.argmax(cnn_lstm(X_test_t), dim=1).cpu().numpy()
global_metrics['CNN-LSTM'] = evaluate(y_test, y_pred_lstm)
print("Pipeline complete!")"""
add_code(cells, dl_models)

plotting = """our_df = pd.DataFrame(global_metrics).T
print("--- PROJECT METRICS ---")
display(our_df)

fig, axes = plt.subplots(3, 2, figsize=(15, 15))
axes = axes.flatten()
for i, metric in enumerate(our_df.columns):
    our_df[metric].plot(kind='bar', ax=axes[i], title=metric, color='skyblue', edgecolor='black')
    axes[i].set_ylim(0, 1.05)
    for p in axes[i].patches:
        axes[i].annotate(f'{p.get_height():.3f}', (p.get_x() * 1.005, p.get_height() * 1.005))
plt.tight_layout()
plt.show()"""
add_code(cells, plotting)

comparison_code = """print("--- BASE PAPER COMPARISON ---")
base_paper = {
    "Decision Tree": {"Accuracy": 0.792, "Precision": 0.887, "Recall": 0.873, "TPR": 0.873, "TNR": 0.227},
    "Balanced Random Forest": {"Accuracy": 0.783, "Precision": 0.810, "Recall": 0.790, "TPR": 0.854, "TNR": 0.320},
    "XGBoost": {"Accuracy": 0.869, "Precision": 0.883, "Recall": 0.980, "TPR": 0.980, "TNR": 0.112},
    "Voting (Hard)": {"Accuracy": 0.831, "Precision": 0.900, "Recall": 0.906, "TPR": 0.906, "TNR": 0.330},
    "Voting (Soft)": {"Accuracy": 0.826, "Precision": 0.897, "Recall": 0.904, "TPR": 0.904, "TNR": 0.289},
    "CNN": {"Accuracy": 0.874, "Precision": 0.874, "Recall": 1.0, "TPR": 1.0, "TNR": 0.0},
    "CNN-LSTM": {"Accuracy": 0.874, "Precision": 0.874, "Recall": 1.0, "TPR": 1.0, "TNR": 0.0}
}
base_df = pd.DataFrame(base_paper).T

for metric in base_df.columns:
    comparison_df = pd.DataFrame({'Base Paper': base_df[metric], 'Our Clone': our_df[metric]})
    ax = comparison_df.plot(kind='bar', figsize=(10, 5), title=f"Comparison: {metric}")
    plt.xticks(rotation=45)
    plt.ylim(0, 1.1)
    plt.legend(loc='lower right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()"""
add_code(cells, comparison_code)

with open('combined_ML_DL/Combined_Traffic_Severity.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("Unified Notebook generated successfully!")
