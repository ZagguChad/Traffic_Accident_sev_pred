import json
import uuid

def add_cell(notebook_path, code_string):
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    
    cell = {
        "cell_type": "code",
        "execution_count": None,
        "id": str(uuid.uuid4())[:8],
        "metadata": {},
        "outputs": [],
        "source": [line + '\n' for line in code_string.split('\n')]
    }
    if cell['source'] and cell['source'][-1].endswith('\n'):
        cell['source'][-1] = cell['source'][-1][:-1]
        
    nb['cells'].append(cell)
    
    with open(notebook_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)

ml_code = """
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

print("--- BASE PAPER COMPARISON ---")
base_paper_ml = {
    "Decision Tree": {"Accuracy": 0.792, "Precision": 0.887, "Recall": 0.873, "TPR": 0.873, "TNR": 0.227},
    "Balanced Random Forest": {"Accuracy": 0.783, "Precision": 0.810, "Recall": 0.790, "TPR": 0.854, "TNR": 0.320},
    "XGBoost": {"Accuracy": 0.869, "Precision": 0.883, "Recall": 0.980, "TPR": 0.980, "TNR": 0.112},
    "Voting (Hard)": {"Accuracy": 0.831, "Precision": 0.900, "Recall": 0.906, "TPR": 0.906, "TNR": 0.330},
    "Voting (Soft)": {"Accuracy": 0.826, "Precision": 0.897, "Recall": 0.904, "TPR": 0.904, "TNR": 0.289}
}

base_df = pd.DataFrame(base_paper_ml).T
our_df = pd.DataFrame(metrics).T

for metric in base_df.columns:
    comparison_df = pd.DataFrame({
        'Base Paper': base_df[metric],
        'Our Clone': our_df[metric]
    })
    
    ax = comparison_df.plot(kind='bar', figsize=(10, 5), title=f"Comparison: {metric}")
    plt.xticks(rotation=45)
    plt.ylim(0, 1.1)
    plt.legend(loc='lower right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()
"""

dl_code = """
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

print("--- BASE PAPER COMPARISON ---")
base_paper_dl = {
    "CNN": {"Accuracy": 0.874, "Precision": 0.874, "Recall": 1.0, "TPR": 1.0, "TNR": 0.0},
    "CNN-LSTM": {"Accuracy": 0.874, "Precision": 0.874, "Recall": 1.0, "TPR": 1.0, "TNR": 0.0}
}

base_df = pd.DataFrame(base_paper_dl).T
our_df = pd.DataFrame(metrics).T

for metric in base_df.columns:
    comparison_df = pd.DataFrame({
        'Base Paper': base_df[metric],
        'Our Clone': our_df[metric]
    })
    
    ax = comparison_df.plot(kind='bar', figsize=(8, 4), title=f"Comparison: {metric}")
    plt.xticks(rotation=0)
    plt.ylim(0, 1.1)
    plt.legend(loc='lower right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()
"""

add_cell("f:/phase_01/Traffic_Severity_Replication_v1.ipynb", ml_code.strip())
add_cell("f:/phase_01/Deep_Learning.ipynb", dl_code.strip())
print("Successfully appended base paper comparison cells to both notebooks.")
