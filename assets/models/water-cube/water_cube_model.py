"""4x4 Water Cube model: a low ETFE envelope with shallow polygonal cushions."""
from pathlib import Path
import os
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'assets/chinese-landmarks'))
from export_plaza import make_model

# Extrazoom discretisation: the same physical shape sampled on a grid DENSITY
# times finer in every axis; DENSITY=1 reproduces the native-rate model exactly.
# SIZE/LOW/HIGH/BASE/TOP stay in logical (native-rate) units and only the grid
# sizes and voxel indices scale inside make_building, so the renderer, which
# reads logical model-space coordinates, keeps its absolute constants.
# render_assets sets OPRL_DENSITY before importing the module, so both the grid
# and the panel layout below pick up the active density.
DENSITY = int(os.environ.get('OPRL_DENSITY', 1))
SIZE = (160, 160, 40)
LOW, HIGH = 14, 146
BASE, TOP = 2, 34
MEMBRANE, ROOF, JOINT, STONE, GLASS, METAL, VENT, WATER, COPING = range(1, 10)
PROP_OFFSET = 32


def sites(width, height, spacing, seed):
    """A staggered, varied foam drawing, simplified for the native game view."""
    rng = np.random.default_rng(seed)
    points = []
    for row, v in enumerate(np.arange(-spacing, height + spacing * 2, spacing * .86)):
        for u in np.arange(-spacing, width + spacing * 2, spacing):
            points.append((u + (row % 2) * spacing / 2 + rng.uniform(-.30, .30) * spacing,
                           v + rng.uniform(-.28, .28) * spacing))
    return np.array(points)


def panel_sites(density):
    """The seeded panel layout scaled to one voxel density; logical 1x at 1.

    Extents, spacing and the spacing-proportional jitter all scale with the
    density, so a denser grid keeps the same cells at the same physical places.
    The facade stretch (TOP-BASE)/23 is a dimensionless lift ratio and is applied
    to the already-scaled vertical span, so it does not itself scale.
    """
    stretch = [1, (TOP-BASE)/23]
    return {
        'roof': sites(132*density, 132*density, 8.4*density, 482),
        'west': sites(132*density, 23*density, 6.8*density, 144) * stretch,
        'east': sites(132*density, 23*density, 6.8*density, 216) * stretch,
        'north': sites(132*density, 23*density, 6.8*density, 355) * stretch,
        'south': sites(132*density, 23*density, 6.8*density, 679) * stretch,
    }


PANELS = panel_sites(DENSITY)


def cushions(u, v, points, scale=DENSITY):
    """Closest cells and their separating line; all coordinates follow the model."""
    first = np.full(u.shape, np.inf)
    second = np.full(u.shape, np.inf)
    owner = np.zeros(u.shape, int)
    runner = np.zeros(u.shape, int)
    for index, (sx, sy) in enumerate(points):
        distance = (u - sx) ** 2 + (v - sy) ** 2
        nearer = distance < first
        next_nearer = ~nearer & (distance < second)
        second = np.where(nearer, first, np.where(next_nearer, distance, second))
        runner = np.where(nearer, owner, np.where(next_nearer, index, runner))
        first = np.where(nearer, distance, first)
        owner = np.where(nearer, index, owner)
    separation = np.linalg.norm(points[owner] - points[runner], axis=-1)
    edge = (second - first) / (2 * separation)
    dx, dy = u - points[owner, 0], v - points[owner, 1]
    # edge is a length in grid units, so its smoothing radius follows the density.
    dome = .85 * (1 - np.exp(-edge / (1.25 * scale)))
    return edge, dx, dy, dome, owner


def make_building():
    # All shape maths runs on the densified grid; every logical constant below is
    # multiplied by d, so a denser grid discretises the same physical shape finer.
    d = DENSITY
    size = (SIZE[0]*d, SIZE[1]*d, SIZE[2]*d)
    lo, hi, base, top = LOW*d, HIGH*d, BASE*d, TOP*d
    panels = panel_sites(d)
    model = np.zeros(size, np.uint8)
    model[:, :, :d] = STONE

    # Open outer paving surrounds a narrow, attached water belt. Bridges connect
    # it to the raised foundation; no border is applied to the map-tile edges.
    model[9*d:151*d, 9*d:151*d, :d] = WATER
    model[12*d:148*d, 12*d:148*d, :2*d] = STONE
    model[13*d:147*d, 13*d:147*d, d:2*d] = COPING
    model[lo:hi, lo:hi, base:top] = MEMBRANE

    uv = np.arange(lo, hi) + .5 - lo
    u, v = np.meshgrid(uv, uv, indexing='ij')
    edge, _, _, dome, _ = cushions(u, v, panels['roof'], d)
    model[lo:hi, lo:hi, top-d:top] = np.where(edge < .27*d, JOINT, ROOF)[..., None]
    top_layer = model[lo:hi, lo:hi, top:top+d]
    top_layer[dome > .59] = ROOF

    u, v = np.meshgrid(uv, np.arange(base, top) + .5 - base, indexing='ij')
    for side, axis, plane, bump in [('west', 0, lo, lo-d),
                                    ('east', 0, hi-d, hi),
                                    ('north', 1, lo, lo-d),
                                    ('south', 1, hi-d, hi)]:
        edge, _, _, dome, _ = cushions(u, v, panels[side], d)
        color = np.where(edge < .27*d, JOINT, MEMBRANE).astype(np.uint8)
        bulge = dome > .63
        if axis == 0:
            model[plane:plane+d, lo:hi, base:top] = color[None]
            surface = model[bump:bump+d, lo:hi, base:top]
            surface[np.broadcast_to(bulge[None], surface.shape)] = MEMBRANE
        else:
            model[lo:hi, plane:plane+d, base:top] = color[:, None]
            surface = model[lo:hi, bump:bump+d, base:top]
            surface[np.broadcast_to(bulge[:, None], surface.shape)] = MEMBRANE

    # Entrance placement is a photo-based composition, not a surveyed door plan.
    # South: a long recessed glass lobby; east: a shorter offset portal.
    model[42*d:114*d, hi-3*d:hi+1*d, base:7*d] = 0
    model[42*d:114*d, hi-4*d:hi-3*d, base:7*d] = GLASS
    model[42*d:114*d, hi-4*d:hi, 7*d:8*d] = METAL
    for x in range(43*d, 114*d, 7*d):
        model[x:x+d, hi-4*d:hi-3*d, base:7*d] = METAL
    model[55*d:76*d, hi-4*d:hi-3*d, base:6*d] = GLASS
    model[54*d:77*d, hi-3*d:153*d, 7*d:8*d] = STONE
    model[54*d:56*d, 151*d:153*d, base:7*d] = METAL
    model[75*d:77*d, 151*d:153*d, base:7*d] = METAL
    model[52*d:79*d, 146*d:154*d, :2*d] = STONE
    model[50*d:81*d, 154*d:156*d, :d] = STONE

    model[hi-3*d:hi+1*d, 85*d:116*d, base:8*d] = 0
    model[hi-4*d:hi-3*d, 85*d:116*d, base:8*d] = GLASS
    for y in range(86*d, 116*d, 6*d):
        model[hi-4*d:hi-3*d, y:y+d, base:8*d] = METAL
    model[hi-3*d:152*d, 84*d:117*d, 8*d:9*d] = STONE
    model[150*d:152*d, 84*d:86*d, base:8*d] = METAL
    model[150*d:152*d, 115*d:117*d, base:8*d] = METAL
    model[146*d:154*d, 83*d:118*d, :2*d] = STONE
    model[154*d:156*d, 81*d:120*d, :d] = STONE

    # Two modest secondary door groups keep the four orientations distinct.
    model[lo-d:lo+3*d, 42*d:63*d, base:7*d] = 0
    model[lo+3*d:lo+4*d, 42*d:63*d, base:7*d] = GLASS
    for y in range(43*d, 63*d, 6*d):
        model[lo+3*d:lo+4*d, y:y+d, base:7*d] = METAL
    model[8*d:lo+3*d, 41*d:64*d, 7*d:8*d] = STONE
    model[6*d:14*d, 40*d:65*d, :2*d] = STONE
    model[92*d:112*d, lo-d:lo+3*d, base:6*d] = 0
    model[92*d:112*d, lo+3*d:lo+4*d, base:6*d] = GLASS
    for x in (94*d, 100*d, 106*d):
        model[x:x+d, lo+3*d:lo+4*d, base:6*d] = METAL
    model[91*d:113*d, 8*d:lo+3*d, 6*d:7*d] = STONE
    model[89*d:115*d, 6*d:14*d, :2*d] = STONE

    # Low roof fittings are kept sparse. Their exact type/count is unverified.
    for x, y, length in [(33, 34, 8), (69, 31, 6), (116, 35, 8),
                         (37, 78, 7), (119, 84, 7), (53, 119, 8), (98, 120, 6)]:
        model[x*d:(x+length)*d, y*d:(y+2)*d, top:top+2*d] = VENT
        model[x*d:(x+length)*d, y*d:(y+2)*d, top+d:top+2*d] = METAL

    # Exact copies of current public adults: five model units tall. The props are
    # authored at 40 voxels/tile, so slice first then upsample the slice xDENSITY.
    public = make_model('walkers')
    people = [public[10:13, 12:14, 1:6], public[10:13, 19:21, 1:6],
              public[26:29, 26:29, 1:6]]
    for i, (x, y, turn) in enumerate([(42, 154, 0), (47, 155, 0),
                                     (86, 153, 1), (155, 100, 1), (155, 108, 2)]):
        person = np.rot90(people[i % 3], turn, axes=(0, 1))
        person = np.repeat(np.repeat(np.repeat(person, d, 0), d, 1), d, 2)
        target = model[x*d:x*d+person.shape[0], y*d:y*d+person.shape[1], d:d+person.shape[2]]
        mask = person != 0
        target[mask] = person[mask] + PROP_OFFSET
    return model
