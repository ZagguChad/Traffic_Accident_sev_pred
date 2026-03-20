import json

def update_notebook_metrics(notebook_path):
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    
    modified = False
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            # Iterate through all lines of source code in the cell
            for i, line in enumerate(cell['source']):
                if "average='macro'" in line:
                    # Target both precision and recall average declarations
                    cell['source'][i] = line.replace("average='macro'", "average='binary', pos_label=1")
                    modified = True
                    
    if modified:
        with open(notebook_path, 'w', encoding='utf-8') as f:
            json.dump(nb, f, indent=1)
        print(f"Successfully updated metrics averaging in {notebook_path}")
    else:
        print(f"No changes required or target code missing in {notebook_path}")

update_notebook_metrics("f:/phase_01/Traffic_Severity_Replication_v1.ipynb")
update_notebook_metrics("f:/phase_01/Deep_Learning.ipynb")
