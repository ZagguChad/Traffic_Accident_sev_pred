import json
import os

path = r'f:\phase_01\combined_ML_DL\Combined_Traffic_Severity_FIXED.ipynb'
out_path = r'f:\phase_01\nb_parsed.txt'

if not os.path.exists(path):
    print(f'File not found: {path}')
    exit(1)

with open(path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

with open(out_path, 'w', encoding='utf-8') as out:
    for i, cell in enumerate(nb.get('cells', [])):
        if cell['cell_type'] == 'code':
            out.write(f'--- Cell {i} ---\n')
            out.write(''.join(cell.get('source', [])) + '\n')
            out.write('--- Outputs ---\n')
            for o in cell.get('outputs', []):
                if o.get('output_type') == 'stream':
                    out.write(''.join(o.get('text', [])) + '\n')
                elif o.get('output_type') in ('execute_result', 'display_data'):
                    if 'text/plain' in o.get('data', {}):
                        out.write(''.join(o['data']['text/plain']) + '\n')
            out.write('\n')
