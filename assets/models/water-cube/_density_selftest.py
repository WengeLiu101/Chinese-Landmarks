"""Density-independence self-test for water_cube_model. Run from repo root:
    PYTHONUTF8=1 python -B assets/models/water-cube/_density_selftest.py
"""
import importlib.util
import os
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]                       # .../chinese-landmarks
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / 'assets' / 'chinese-landmarks'))

MODEL = HERE / 'water_cube_model.py'
NPZ = HERE / 'model.npz'
ENV = 'OPRL_DENSITY'


def load(density):
    """Import a fresh module instance at one density, the same way
    render_assets.load_inputs does it (OPRL_DENSITY set before exec_module)."""
    os.environ[ENV] = str(density)
    try:
        spec = importlib.util.spec_from_file_location(f'wc_d{density}', MODEL)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        os.environ.pop(ENV, None)
    return module


m1 = load(1)
m4 = load(4)
print('module DENSITY at import : 1x ->', m1.DENSITY, '| 4x ->', m4.DENSITY)

# ---- (a) DENSITY=1 identical to the committed array ----------------------
committed = np.load(NPZ)['model']
one = m1.make_building()
a_ok = bool(np.array_equal(one, committed))
print('(a) DENSITY=1 == committed npz["model"] :', a_ok,
      '| shape', one.shape, 'committed', committed.shape)

# ---- (b) DENSITY=4 shape is exactly 4x on every axis ---------------------
four = m4.make_building()
b_ok = four.shape == tuple(4 * s for s in one.shape)
print('(b) DENSITY=4 shape                     :', four.shape,
      '| 4x of', one.shape, '->', b_ok)

# ---- (c) occupancy downsample agreement ----------------------------------
sx, sy, sz = one.shape
down = four.reshape(sx, 4, sy, 4, sz, 4).any(axis=(1, 3, 5))
occ1 = one != 0
total = occ1.size
diff = int(np.count_nonzero(down != occ1))
agree = 100.0 * (total - diff) / total
c_ok = agree >= 99.0
print('(c) occupancy agreement                 : %.4f%%  (%d differing voxels / %d)'
      % (agree, diff, total))
print('     downsampled occupied=%d  DENSITY=1 occupied=%d  '
      'missed=%d  added=%d'
      % (int(down.sum()), int(occ1.sum()), int((occ1 & ~down).sum()),
         int((down & ~occ1).sum())))

# ---- (d) PANELS: same point count, spread exactly 4x ---------------------
print('(d) PANELS layout')
d_ok = True
for key in m1.PANELS:
    p1, p4 = m1.PANELS[key], m4.PANELS[key]
    span1 = p1.max(axis=0) - p1.min(axis=0)
    span4 = p4.max(axis=0) - p4.min(axis=0)
    count_ok = len(p1) == len(p4)
    spread_ok = bool(np.allclose(span4, 4 * span1, rtol=0, atol=1e-9))
    exact_ok = bool(np.array_equal(p4, 4 * p1))
    d_ok &= count_ok and spread_ok and exact_ok
    print('     %-5s points %d/%d  span %s -> %s  4x=%s  exact(4*P1)=%s'
          % (key, len(p1), len(p4), np.round(span1, 3).tolist(),
             np.round(span4, 3).tolist(), spread_ok, exact_ok))

# ---- (e) renderer contract: exported constants stay logical 1x -----------
const_ok = (m1.LOW, m1.HIGH, m1.BASE, m1.TOP) == (14, 146, 2, 34) \
    and (m1.SIZE == (160, 160, 40)) \
    and (m1.MEMBRANE, m1.ROOF, m1.JOINT, m1.STONE, m1.GLASS, m1.METAL,
         m1.VENT, m1.WATER, m1.COPING) == tuple(range(1, 10)) \
    and m1.PROP_OFFSET == 32
print('(e) renderer constants preserved        :', const_ok,
      '| LOW/HIGH/BASE/TOP', (m1.LOW, m1.HIGH, m1.BASE, m1.TOP),
      '| PANELS logical at 1x', bool(np.array_equal(m1.PANELS['roof'],
                                                    m1.panel_sites(1)['roof'])))

try:
    import renderer
    frame = renderer.render(one, 0)
    print('(e) renderer.render(1x model, view 0)   : OK  frame sprites',
          [np.asarray(a).shape for a in frame[2:5]])
except Exception as exc:                     # pragma: no cover - diagnostics only
    print('(e) renderer smoke test                 : skipped ->', type(exc).__name__, exc)

print('ALL:', bool(a_ok and b_ok and c_ok and d_ok and const_ok))
