"""OPRL v5 shared, screen-aligned stone paving (40 model units per map tile)."""
from pathlib import Path
import json
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
PALETTE = np.array(json.loads((ROOT / 'ttd_dos_palette.json').read_text()), dtype=np.uint8)
TILE = 40
BASE_SCALE = .8             # 原生 1x 的像素/「逻辑模型单位」；NML 世界量纲（zoffset/zextent）恒用它
ZOOM = 1                    # 屏幕放大倍率：1 = 原生 1x，4 = 4x extrazoom
DENSITY = 1                 # 体素密度：d 表示每格量 40*d 个体素，模型数组也整体放大 d 倍
SCALE = BASE_SCALE * ZOOM / DENSITY   # 「模型数组单位」→ 屏幕像素
STONE, JOINT, CURB, SHADOW, SHADOW_JOINT = 11, 10, 12, 8, 7


def _apply():
    """把 ZOOM / DENSITY 派生出的 SCALE 同步给其它已加载模块。

    模块用 ``from plaza_material import SCALE`` 拿到的是一份拷贝，改这里不会
    自动生效，因此逐一回写。渲染器按需重新导入即可取到新值。
    """
    global SCALE
    SCALE = BASE_SCALE * ZOOM / DENSITY
    import sys
    for name in ('render_core', 'sprite_pipeline'):
        module = sys.modules.get(name)
        if module is None:
            continue
        module.SCALE = SCALE
        for attr, value in (('ZOOM', ZOOM), ('DENSITY', DENSITY)):
            if hasattr(module, attr):
                setattr(module, attr, value)


def set_zoom(zoom):
    """切换屏幕放大倍率（1 = 原生 1x，4 = 4x extrazoom）。"""
    global ZOOM
    ZOOM = int(zoom)
    _apply()


def set_density(density):
    """切换模型体素密度（1 = 每格 40 体素，4 = 每格 160 体素）。"""
    global DENSITY
    DENSITY = int(density)
    _apply()


def px(*values):
    """把屏幕像素常量（canvas / origin / padding）随 ZOOM 一同缩放。

    单个参数返回标量，多个参数返回元组，便于 canvas=(w, h) 与 padding 混用。
    """
    scaled = tuple(int(round(value * ZOOM)) for value in values)
    return scaled[0] if len(scaled) == 1 else scaled
SAFE = {0} | (set(range(1, 215)) - set(range(80, 88)) - set(range(198, 206)))


def paving(x, y, shadow=False, *, shadow_colors=(SHADOW, SHADOW_JOINT)):
    """20 x 10 staggered slabs, both axes repeat every 40 units.

    Coordinates are in the rotated world plane. Rotating scenery never rotates
    the shared paving or its seam phase. No per-tile frame or texture noise.
    """
    x, y = np.floor(x).astype(int), np.floor(y).astype(int)
    seams = (y % 10 == 0) | ((x + ((y // 10) % 2) * 10) % 20 == 0)
    return np.where(shadow, np.where(seams, shadow_colors[1], shadow_colors[0]),
                    np.where(seams, JOINT, STONE)).astype(np.uint8)


def save_p(array, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(array.astype(np.uint8)).convert('P')
    im.putpalette(PALETTE.ravel().tolist())
    im.save(path, transparency=0, optimize=False, bits=8)
    return im


def validate_png(path):
    with Image.open(path) as im:
        assert im.mode == 'P' and im.info.get('transparency') == 0, path
        assert im.getpalette() == PALETTE.ravel().tolist(), path
        assert set(np.unique(np.array(im))) <= SAFE, path
        assert Path(path).read_bytes()[24:26] == bytes([8, 3]), path


def font(size):
    from PIL import ImageFont
    return ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', size)
