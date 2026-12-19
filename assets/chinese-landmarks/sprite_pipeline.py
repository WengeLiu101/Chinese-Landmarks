"""Shared render cache, tiled sprites, NML graphics and compilation."""
from pathlib import Path
import math
import subprocess
import numpy as np
from PIL import Image
from plaza_material import (BASE_SCALE, DENSITY, SCALE, TILE, ZOOM, PALETTE,
                            save_p, validate_png)

ZOOM_CONSTANTS = {2: 'ZOOM_LEVEL_IN_2X', 4: 'ZOOM_LEVEL_IN_4X'}

RESULT_KEYS = ('ground', 'go', 'building', 'bo', 'composed', 'xyz', 'hit', 'origin', 'tiles')


def crop(array, mask, anchor):
    yy, xx = np.nonzero(mask)
    # Empty tiles are real NML sprites, represented by one transparent pixel.
    if not len(xx):
        return np.zeros((1, 1), np.uint8), (0, 0), (0, 0, 1, 1)
    l, t, r, b = map(int, (xx.min(), yy.min(), xx.max() + 1, yy.max() + 1))
    return np.where(mask, array, 0)[t:b, l:r], (l - anchor[0], t - anchor[1]), (l, t, r, b)


def crop_rgba(rgba, mask, anchor):
    """4x 32bpp 图层：按同一 mask 裁剪，层外像素 alpha 归零。"""
    yy, xx = np.nonzero(mask)
    if not len(xx):
        return np.zeros((1, 1, 4), np.uint8), (0, 0), (0, 0, 1, 1)
    l, t, r, b = map(int, (xx.min(), yy.min(), xx.max() + 1, yy.max() + 1))
    out = rgba[t:b, l:r].copy()
    out[~mask[t:b, l:r]] = 0
    return out, (l - anchor[0], t - anchor[1]), (l, t, r, b)


def tile_anchor(origin, tx, ty):
    # 每格 = TILE * DENSITY 个体素 → 屏幕像素数与密度无关
    return (origin[0] + round(TILE * DENSITY * SCALE) * (ty - tx),
            origin[1] + round(TILE * DENSITY * SCALE / 2) * (tx + ty))


def save_render(arrays, directory, view):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / f'render-view{view}.npz', **dict(zip(RESULT_KEYS, arrays)))
    path = directory / f'view{view}-1x-8bpp.png'
    save_p(arrays[4], path)
    validate_png(path)


# ---- 32bpp 4x：调色板索引 → RGBA + 世界空间颗粒 ---------------------------
def palette_rgba(pixels):
    """把 8bpp 调色板索引转成 32bpp RGBA（索引 0 = 透明）。"""
    rgba = np.empty((*pixels.shape, 4), np.uint8)
    rgba[..., :3] = PALETTE[pixels]
    rgba[..., 3] = np.where(pixels == 0, 0, 255).astype(np.uint8)
    return rgba


def _hash_ints(ix, iy, iz, seed=0):
    h = ((ix.astype(np.int64) * 73856093) ^ (iy.astype(np.int64) * 19349663)
         ^ (iz.astype(np.int64) * 83492791) ^ (int(seed) * 2654435761)) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return (h ^ (h >> 16)) & 0xFFFFFFFF


def _grain_factor(v, amp):
    """v 为中心化的均匀值（约 [-0.64,0.64]）→ 乘性系数 1±amp。"""
    return 1.0 + amp * 2.0 * v


def add_screen_grain(rgba, amp=0.010, seed=0):
    """屏幕空间两倍频颗粒；没有世界坐标的层（购买图标/广场）用它。"""
    if amp <= 0:
        return rgba
    h, w = rgba.shape[:2]
    yy, xx = np.indices((h, w), dtype=np.int64)
    z = np.zeros_like(xx)
    v = _hash_ints(xx, yy, z, seed) / 4294967295.0 - 0.5
    vc = _hash_ints(xx >> 2, yy >> 2, z, seed + 17) / 4294967295.0 - 0.5
    f = _grain_factor(v * 0.72 + vc * 0.56, amp).astype(np.float32)
    rgb = rgba[..., :3].astype(np.float32) * f[..., None]
    rgba[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    return rgba


def add_world_grain(rgba, xyz, amp=0.014, scale=0.30, seed=0):
    """世界空间颗粒：锚在模型坐标上，模型旋转时颗粒跟着走。

    xyz 来自 render_core 的逻辑坐标（已除以 DENSITY），只在 alpha>0 的像素上采样。
    scale 是颗粒胞元边长（模型单位）；4x 下 1 模型单位≈6.4 px，所以 0.30≈2 px。
    """
    if amp <= 0:
        return rgba
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    ix = np.floor(x / scale).astype(np.int64)
    iy = np.floor(y / scale).astype(np.int64)
    iz = np.floor(z / scale).astype(np.int64)
    v = _hash_ints(ix, iy, iz, seed) / 4294967295.0 - 0.5
    vc = _hash_ints(ix >> 2, iy >> 2, iz >> 2, seed + 19) / 4294967295.0 - 0.5
    f = _grain_factor(v * 0.72 + vc * 0.56, amp).astype(np.float32)
    rgb = rgba[..., :3].astype(np.float32) * f[..., None]
    rgba[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    return rgba


def save_rgba(rgba, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(rgba, 'RGBA')
    im.save(path, optimize=False)
    return im


def validate_rgba(path):
    with Image.open(path) as im:
        assert im.mode == 'RGBA', path
        a = np.array(im)
        assert a.ndim == 3 and a.shape[2] == 4, path


def rgba_downsample(pal_hi, ss):
    """调色板高倍渲染 → 32bpp RGBA 平均降采样（Alpha 加权）。

    ss>1 时边缘得到真正的半透明抗锯齿；内部仍是精确的调色板颜色。
    """
    if ss == 1:
        return palette_rgba(pal_hi)
    h, w = pal_hi.shape[0] // ss, pal_hi.shape[1] // ss
    hi = PALETTE[pal_hi]                      # H×W×3
    cov = pal_hi != 0
    hb = hi.reshape(h, ss, w, ss, 3)
    cnt = cov.reshape(h, ss, w, ss).sum(axis=(1, 3)).astype(np.float32)
    rgb = (hb.astype(np.float32) * cov.reshape(h, ss, w, ss, 1)).sum(axis=(1, 3))
    out = np.zeros((h, w, 4), np.uint8)
    nz = cnt > 0
    out[..., :3][nz] = np.clip(rgb[nz] / cnt[nz, None], 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(np.round(cnt / (ss * ss) * 255.0), 0, 255).astype(np.uint8)
    return out


def write_sprite(output, path, name, pixels, offset, zoom=1, rgba=None):
    """写出一张精灵。zoom==1 定义 8bpp spriteset；zoom>1 追加 32bpp alternative。"""
    if zoom == 1:
        save_p(pixels, Path(output) / path)
        validate_png(Path(output) / path)
    else:
        assert zoom in ZOOM_CONSTANTS, zoom
        if rgba is None:
            rgba = palette_rgba(pixels)
            seed = sum(name.encode('utf-8')) + sum(path.encode('utf-8'))
            add_screen_grain(rgba, 0.010, seed)
        save_rgba(rgba, Path(output) / path)
        validate_rgba(Path(output) / path)
    height, width = pixels.shape
    if zoom == 1:
        head = f'spriteset({name}, "{path}")'
    else:
        head = f'alternative_sprites({name}, {ZOOM_CONSTANTS[zoom]}, BIT_DEPTH_32BPP, "{path}")'
    return [head + ' {',
            f'    [0, 0, {width}, {height}, {offset[0]}, {offset[1]}]', '}']


def _extend_layer_owner(base, owner, rgba, passes=2):
    """4x RGBA 抗锯齿边缘的瓦片归属：把 alpha>0 但众数层为空的边缘像素
    分配给相邻的实体瓦片。

    旧逻辑只用众数调色板 mask（building != 0）切 RGBA，ss×ss 块里只有
    1~3 个采样命中建筑的像素众数为透明，被整块丢掉 → 4x 边缘退化成硬锯齿。
    这里从实体像素向 8 邻域做确定性扩散（固定方向顺序，不重复归属），
    只接收 rgba alpha>0 的边缘像素；实体像素归属保持原 bo/go 不变。
    """
    own = np.where(base != 0, owner, -1).astype(np.int32)
    alpha = rgba[..., 3] > 0
    H, W = own.shape
    # 固定顺序保证同一个边缘像素只落入一个瓦片，避免相邻精灵重复绘制。
    dirs = ((-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, -1), (-1, 1), (1, -1), (1, 1))
    for _ in range(passes):
        unknown = alpha & (own < 0)
        if not unknown.any():
            break
        progress = False
        for dy, dx in dirs:
            shifted = np.full_like(own, -1)
            sy0, sy1 = max(0, -dy), H - max(0, dy)
            sx0, sx1 = max(0, -dx), W - max(0, dx)
            dy0, dy1 = max(0, dy), H - max(0, -dy)
            dx0, dx1 = max(0, dx), W - max(0, -dx)
            if sy0 >= sy1 or sx0 >= sx1:
                continue
            shifted[dy0:dy1, dx0:dx1] = own[sy0:sy1, sx0:sx1]
            fill = unknown & (shifted >= 0)
            if fill.any():
                own[fill] = shifted[fill]
                unknown &= ~fill
                progress = True
        if not progress:
            break
    return own


def export_tiles(output, folder, arrays, view, prefix, tile_switch, bands=(), zoom=1,
                 wanted=None, rgba_layers=None):
    """Export ground/building slices and one relative-position switch.

    bands contains (label, model_z_min, model_z_max, NML_zoffset), only for
    objects exceeding a single NML height volume (the current tower).
    Object IDs, introduction dates and package versions remain package data.

    zoom == 1 emits the primary 8bpp spriteset/spritelayout definitions; zoom > 1
    emits 32bpp alternative_sprites records.  For zoom>1 the optional
    ``rgba_layers`` dict carries pre-downsampled RGBA layers ('g' ground /
    'b' building) so supersampled edges stay anti-aliased instead of going
    through the palette-index mode downsample.
    ``wanted`` is the set of (tx, ty, kind) the zoom-1 pass actually emitted.
    """
    ground, go, building, bo, composed, xyz, hit, origin, tiles = arrays
    nx, ny = tiles
    lines, records = [], []
    covered = np.zeros(composed.shape, bool)
    expected = np.zeros(composed.shape, composed.dtype)
    # 只有无 bands 的 4x 图层用扩展后的 RGBA 归属 mask；bands（明珠）仍按原切层。
    owner_layers = None
    if zoom != 1 and rgba_layers is not None and not bands:
        owner_layers = {
            'g': _extend_layer_owner(ground, go, rgba_layers['g']),
            'b': _extend_layer_owner(building, bo, rgba_layers['b']),
        }
    subdir = f'sprites/{folder}' if zoom == 1 else f'sprites/{folder}/{zoom}x'
    for ty in range(ny):
        for tx in range(nx):
            tile = tx + nx * ty
            anchor = tile_anchor(origin, tx, ty)
            suffix = f'v{view}_{tx}_{ty}'
            gmask = (ground != 0) & (go == tile)
            if owner_layers is not None:
                gmask = owner_layers['g'] == tile
            layers = [('g', ground, gmask, 0, 0)]
            if bands:
                for label, zmin, zmax, zoffset in bands:
                    mask = hit & (bo == tile) & (xyz[:, :, 2] >= zmin) & (xyz[:, :, 2] < zmax)
                    forced = wanted is not None and (tx, ty, label) in wanted
                    if mask.any() or forced:
                        top = (math.ceil((int(xyz[:, :, 2][mask].max()) + 1) * BASE_SCALE)
                               if mask.any() else zoffset + 1)
                        layers.append((label, building, mask, zoffset, max(1, min(255, top - zoffset))))
            else:
                mask = hit & (bo == tile)
                extent = math.ceil((int(xyz[:, :, 2][mask].max()) + 1) * BASE_SCALE) if mask.any() else 1
                bmask = (building != 0) & (bo == tile)
                if owner_layers is not None:
                    bmask = owner_layers['b'] == tile
                layers.append(('b', building, bmask, 0, extent))
            blocks = []
            for kind, array, mask, zoffset, extent in layers:
                if wanted is not None and (tx, ty, kind) not in wanted:
                    continue
                covered |= mask & (array != 0)
                expected[mask & (array != 0)] = array[mask & (array != 0)]
                filename = f'g_{suffix}' if kind == 'g' else f'b_{suffix}' + (f'_{kind}' if bands else '')
                pixels, offset, rectangle = crop(array, mask, anchor)
                xoff, yoff = offset
                if mask.any():
                    yoff += zoffset * ZOOM
                path = f'{subdir}/{filename}.png'
                symbol = prefix + filename
                rgba = None
                if zoom != 1 and rgba_layers is not None:
                    key = 'g' if kind == 'g' else 'b'
                    rgba, _, _ = crop_rgba(rgba_layers[key], mask, anchor)
                lines += write_sprite(output, path, symbol, pixels, (xoff, yoff), zoom, rgba=rgba)
                height, width = pixels.shape
                records.append(dict(view=view, tile=[tx, ty], kind=kind, file=path,
                                    width=width, height=height, xoffset=xoff, yoffset=yoff,
                                    zoffset=zoffset, zextent=extent, source_rectangle=list(rectangle)))
                if kind == 'g':
                    blocks.append(f'    ground {{ sprite: {symbol}; }}')
                else:
                    assert -128 <= zoffset <= 127 and 1 <= extent <= 255
                    if mask.any():
                        assert -32 * ZOOM <= xoff and xoff + width <= 32 * ZOOM and yoff >= -200 * ZOOM
                    elevation = f' zoffset: {zoffset};' if bands else ''
                    blocks.append(f'    building {{ sprite: {symbol};{elevation} zextent: {extent}; }}')
            if zoom == 1:
                lines += [f'spritelayout {prefix}layout_{suffix} {{', *blocks, '}']
    # Check exported PNG pixels and offsets, including the tower's raised anchor.
    if zoom == 1:
        rebuilt = reassemble(output, records, origin, composed.shape)
        assert np.array_equal(expected, composed), (folder, view, zoom)
        if wanted is not None and not np.array_equal(rebuilt, expected):
            bad = int((rebuilt != expected).sum())
            print(f'  note: {folder} view{view} zoom{zoom} reassembly differs in {bad} px', flush=True)
    # 4x 32bpp：RGBA 平均降采样/颗粒不再能逐像素还原成调色板索引；几何对齐由 wanted/记录偏移保证。
    if zoom != 1:
        return lines, records
    lines.append(f'switch (FEAT_OBJECTS, SELF, {tile_switch}_{view}, relative_pos) {{')
    for ty in range(ny):
        for tx in range(nx):
            lines.append(f'    relative_coord({tx},{ty}): {prefix}layout_v{view}_{tx}_{ty};')
    lines += [f'    {prefix}layout_v{view}_0_0;', '}']
    return lines, records


def reassemble(output, records, origin, shape):
    assembled = np.zeros(shape, np.uint8)
    for ground in (True, False):
        for rec in records:
            if (rec['kind'] == 'g') != ground:
                continue
            pixels = np.array(Image.open(Path(output) / rec['file']))
            if not pixels.any():
                continue
            tx, ty = rec['tile']
            ax, ay = tile_anchor(origin, tx, ty)
            x = ax + rec['xoffset']
            y = ay - rec['zoffset'] * ZOOM + rec['yoffset']
            target = assembled[y:y + rec['height'], x:x + rec['width']]
            target[pixels != 0] = pixels[pixels != 0]
    return assembled


def purchase_pixels(composed, scale):
    im = Image.fromarray(composed)
    im = im.crop(im.getbbox())
    return np.array(im.resize((round(im.width * scale), round(im.height * scale)), Image.Resampling.NEAREST))


def compile_grf(directory):
    run = subprocess.run(
        ['nmlc', '--no-cache', '--palette=DEFAULT', '--grf=oriental-pearl.grf',
         '--nfo=oriental-pearl.nfo', '--md5=oriental-pearl.md5', 'oriental-pearl.nml'],
        cwd=directory, text=True, capture_output=True)
    (Path(directory) / 'compile.log').write_text(run.stdout + run.stderr, encoding='utf-8')
    run.check_returncode()
    return run
