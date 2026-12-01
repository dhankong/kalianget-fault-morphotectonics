"""setup_inputs.py - build the folder layout expected by the scripts (00_input/<layer>/<layer>.shp).

Usage:  python scripts/setup_inputs.py <path to DEMNAS_8m_UTM49S_Wadaslintang.tif>
It copies the interpretation layers of data/interpretation into 00_input and the DEM into 00_input.
Layers digitised from the geological sheets (STRIKE-SLIP FAULT, formations, sheet faults) and the DEM are NOT in this repository (see README); the script lists what is still missing.
"""
import os, sys, shutil
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'data', 'interpretation'); DST = os.path.join(ROOT, '00_input')
NAMES = {'Rotation_Block': 'Rotation Block', 'Rotation_Block_Peak': 'Rotation Block Peak', 'Unrotated_Block': 'Unrotated Block',
         'Unrotated_Block_Peak': 'Unrotated Block Peak', 'WEST_FAULT_ZONE': 'WEST FAULT ZONE', 'EAST_FAULT_ZONE': 'EAST FAULT ZONE', 'waduk': 'waduk'}
os.makedirs(DST, exist_ok=True)
for stem, name in NAMES.items():
    os.makedirs(os.path.join(DST, name), exist_ok=True)
    for ext in ('shp', 'shx', 'dbf', 'prj', 'cpg'):
        f = os.path.join(SRC, f'{stem}.{ext}')
        if os.path.exists(f): shutil.copy(f, os.path.join(DST, name, f'{name}.{ext}'))
if len(sys.argv) > 1 and os.path.exists(sys.argv[1]): shutil.copy(sys.argv[1], os.path.join(DST, 'DEMNAS_8m_UTM49S_Wadaslintang.tif')); print('DEM copied')
else: print('DEM missing: pass the path of DEMNAS_8m_UTM49S_Wadaslintang.tif (UTM 49S) as first argument')
print('Still to be provided by the user: STRIKE-SLIP FAULT (03_rotated_block.py), batas_sekitar_sesar and the geological-sheet layers (see README).')
