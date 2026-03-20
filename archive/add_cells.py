import json

def add_cells(notebook_path, cells_to_add):
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    
    # Change the cell IDs to avoid duplicates if run multiple times
    import uuid
    for cell in cells_to_add:
        cell['id'] = str(uuid.uuid4())[:8]
        
    nb['cells'].extend(cells_to_add)
    
    with open(notebook_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)

# The cell to display the DataFrame and plots
display_cell = {
 "cell_type": "code",
 "execution_count": None,
 "id": "",
 "metadata": {},
 "outputs": [],
 "source": [
  "import pandas as pd\n",
  "import matplotlib.pyplot as plt\n",
  "\n",
  "print(\"Evaluation Metrics Summary:\")\n",
  "metrics_df = pd.DataFrame(metrics).T\n",
  "display(metrics_df)\n",
  "\n",
  "# Visualizing Proving Metrics\n",
  "fig, axes = plt.subplots(3, 2, figsize=(15, 15))\n",
  "axes = axes.flatten()\n",
  "for i, metric in enumerate(metrics_df.columns):\n",
  "    metrics_df[metric].plot(kind='bar', ax=axes[i], title=metric, color='skyblue', edgecolor='black')\n",
  "    axes[i].set_ylim(0, 1.05)\n",
  "    axes[i].tick_params(axis='x', rotation=45)\n",
  "    for p in axes[i].patches:\n",
  "        axes[i].annotate(f'{p.get_height():.3f}', (p.get_x() * 1.005, p.get_height() * 1.005))\n",
  "plt.tight_layout()\n",
  "plt.show()\n"
 ]
}

add_cells("f:/phase_01/Traffic_Severity_Replication_v1.ipynb", [display_cell])
add_cells("f:/phase_01/Deep_Learning.ipynb", [display_cell])
print("Successfully appended evaluation cells to both notebooks.")
