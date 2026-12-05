"""Export reusable character master specs + turnaround PNGs per character."""
import os, json
import numpy as np
from PIL import Image
from characters import CHARS, EXPR
import sheets

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
for key in ('robito', 'david', 'lisa'):
    C = CHARS[key]
    nm = C['name']
    d = os.path.join(ROOT, 'Character_Master_Assets', nm.capitalize())
    os.makedirs(d, exist_ok=True)
    spec = {k: (v.tolist() if isinstance(v, np.ndarray) else
                [x.tolist() for x in v] if isinstance(v, tuple) and len(v) and isinstance(v[0], np.ndarray) else v)
            for k, v in C.items()}
    spec['_note'] = 'Locked master. Render with Project/characters.py draw_swimmer(key=%r). Colours are 0-1 RGB.' % key
    json.dump(spec, open(os.path.join(d, f'{nm}_MASTER_spec.json'), 'w'), indent=1)
    sheets.model_sheet(key).save(os.path.join(d, f'{nm}_MASTER.png'))
json.dump(EXPR, open(os.path.join(ROOT, 'Character_Master_Assets', 'Expression_Library', 'expression_rig_presets.json'), 'w'), indent=1)
print('ok')
