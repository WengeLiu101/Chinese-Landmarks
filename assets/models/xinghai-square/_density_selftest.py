"""DENSITY self-test for xinghai_model.py.

(a) DENSITY=1 build must equal the committed model.npz['model'].
(b) DENSITY=4 build must be exactly 4x larger on every axis.
(c) Downsampling the DENSITY=4 occupancy by any() over each 4x4x4 block must
    reproduce the DENSITY=1 occupancy (same physical shape, finer voxels).
"""
import sys
import types
import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SHARED = ROOT / 'assets' / 'chinese-landmarks'
sys.path.insert(0, str(SHARED))
sys.path.insert(0, str(HERE))


def build(density):
    """Execute the module source with DENSITY overridden, then build the model."""
    source = (HERE / 'xinghai_model.py').read_text(encoding='utf-8')
    source = source.replace('DENSITY = 1', f'DENSITY = {density}', 1)
    module = types.ModuleType(f'xinghai_model_d{density}')
    module.__file__ = str(HERE / 'xinghai_model.py')
    sys.modules[module.__name__] = module
    exec(compile(source, module.__file__, 'exec'), module.__dict__)
    return module, module.make_model_array()


committed = np.load(HERE / 'model.npz')['model']

mod1, m1 = build(1)
mod4, m4 = build(4)

print('=== (a) DENSITY=1 vs committed model.npz ===')
print('generated shape :', np.shape(m1), 'dtype', m1.dtype)
print('committed shape :', np.shape(committed), 'dtype', committed.dtype)
identical = np.array_equal(m1, committed)
print('array_equal     :', identical)
print('differing voxels:', int(np.count_nonzero(m1 != committed)))

print()
print('=== (b) DENSITY=4 shape ===')
print('DENSITY=1 shape :', np.shape(m1))
print('DENSITY=4 shape :', np.shape(m4))
expected = tuple(np.array(np.shape(m1)) * 4)
print('expected 4x     :', expected)
print('exact 4x every axis:', tuple(np.shape(m4)) == expected)

print()
print('=== (c) 4x4x4 any() downsample of DENSITY=4 vs DENSITY=1 occupancy ===')
occ4 = (m4 != 0).reshape(200, 4, 200, 4, 88, 4).any(axis=(1, 3, 5))
occ1 = m1 != 0
diff = int(np.count_nonzero(occ4 != occ1))
total = int(occ1.size)
print('downsampled shape:', occ4.shape)
print('differing voxels :', diff, 'of', total)
print('agreement        : %.4f%%' % (100.0 * (total - diff) / total))

print()
print('=== exported constants at DENSITY=4 (sanity) ===')
for name in ('SIZE', 'HEIGHT', 'CENTER', 'PLAZA_TOP', 'PROP_OFFSET', 'HUABIAO_ENLARGEMENT',
             'OUTER_RADIUS', 'INNER_RADIUS', 'HUABIAO_TOP', 'LAMP_TOP'):
    print(f'  {name:20s} {getattr(mod1, name)!r:>10}  ->  {getattr(mod4, name)!r}')
print('  LAMP_CENTERS[0]      ', mod1.LAMP_CENTERS[0], ' -> ', mod4.LAMP_CENTERS[0])
print('  huabiao_z(7)         ', mod1.huabiao_z(7), ' -> ', mod4.huabiao_z(7))
