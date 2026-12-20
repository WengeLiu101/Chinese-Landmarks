"""Build current model adapters through the shared renderer and sprite pipeline."""
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import plaza_material
from plaza_material import PALETTE, save_p, validate_png
from sprite_pipeline import (RESULT_KEYS, crop, save_render, write_sprite, export_tiles,
                             purchase_pixels, compile_grf, rgba_downsample, palette_rgba,
                             add_screen_grain, add_world_grain, validate_rgba)
import export_plaza
from render_core import SUN_VECTOR, DEFAULT_SCENE

EXTRA_ZOOM = 4  # 4x extrazoom：追加 alternative_sprites 图集，1x 定义保持不变

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT.parent
PACKAGE_SOURCE = ASSETS / 'package'
REFERENCE = ASSETS / 'reference'
DEFAULT_OUTPUT = ASSETS.parent / 'build/current'
ASSET_FRAGMENTS = ('oriental-pearl-object.nml', 'tiananmen.nml', 'temple-of-heaven.nml',
                  'water-cube.nml', 'xian-bell-tower.nml', 'canton-tower.nml',
                  'xinghai-square.nml', 'yellow-crane-tower.nml', 'gate-to-the-east.nml',
                  'china-art-museum.nml', 'zhencheng-lou.nml',
                  'harbin-saint-sophia.nml', 'beijing-national-stadium.nml')
FRAGMENTS = ('grf.nml', 'grf-industry.nml', 'plaza.nml', *ASSET_FRAGMENTS, 'industries.nml')


@dataclass(frozen=True)
class Menu:
    scale: float | None = None
    max_size: tuple = (128, 88)
    allow_upscale: bool = False
    baseline: int | None = None
    filename: str = 'purchase{view}.png'


@dataclass(frozen=True)
class Asset:
    name: str
    source: str
    model: str
    folder: str
    prefix: str
    tile_switch: str
    fragment: str
    footer: str
    bands: tuple = ()
    model_keys: tuple = ('model',)
    menu: Menu = Menu()
    generator: tuple | None = None   # (module file, entry point)：高密度时按密度重建模型
    refiner: tuple | None = None     # (module file, entry)：无生成器时的 4x 解析重建（1x 仍用 npz）
    density: int | None = None       # 该模型单独的体素密度（None = 用 --density）
    supersample: bool = True         # 4x 是否 2 倍超采样后再按众数降采样（模型越大越慢）


CURRENT = (
    Asset('pearl', 'models/oriental-pearl', 'model.npz',
          'oriental-pearl', '', 'tile_view', 'oriental-pearl-object.nml',
          'world_graphics', (('low', 1, 160, 0), ('high', 160, 310, 127)),
          menu=Menu(scale=.5, baseline=32, filename='purchase-view{view}.png'),
          generator=('pearl_model.py', 'generate_model'), density=4, supersample=False),
    Asset('tiananmen', 'models/tiananmen', 'model.npz',
          'tiananmen', 'tam_', 'tam_tiles', 'tiananmen.nml', 'tam_world',
          menu=Menu(allow_upscale=True), refiner=('tiananmen_refine.py', 'rebuild'),
          density=4, supersample=False),
    Asset('temple', 'models/temple-of-heaven', 'model.npz',
          'temple-of-heaven', 'toh_', 'toh_tiles', 'temple-of-heaven.nml', 'toh_world',
          refiner=('temple_refine.py', 'rebuild'), density=6, supersample=True),
    Asset('water-cube', 'models/water-cube', 'model.npz',
          'water-cube', 'wc_', 'wc_tiles', 'water-cube.nml', 'wc_world',
          generator=('water_cube_model.py', 'make_building')),
    Asset('xian-bell-tower', 'models/xian-bell-tower', 'model.npz',
          'xian-bell-tower', 'xbt_', 'xbt_tiles', 'xian-bell-tower.nml', 'xbt_world',
          generator=('xian_bell_tower_model.py', 'make_building')),
    Asset('canton-tower', 'models/canton-tower', 'model.npz',
          'canton-tower', 'ct_', 'ct_tiles', 'canton-tower.nml', 'ct_world',
          (('low', 1, 160, 0), ('high', 160, 400, 127)),
          menu=Menu(scale=.38, baseline=32),
          generator=('canton_tower_model.py', 'make_model'), supersample=False),
    Asset('xinghai-square', 'models/xinghai-square', 'model.npz',
          'xinghai-square', 'xh_', 'xh_tiles', 'xinghai-square.nml', 'xh_world',
          generator=('xinghai_model.py', 'make_model_array')),
    Asset('yellow-crane-tower', 'models/yellow-crane-tower', 'model.npz',
          'yellow-crane-tower', 'yct_', 'yct_tiles', 'yellow-crane-tower.nml', 'yct_world',
          generator=('tower_model.py', 'make_model')),
    Asset('gate-to-the-east', 'models/gate-to-the-east', 'model.npz',
          'gate-to-the-east', 'gte_', 'gte_tiles', 'gate-to-the-east.nml', 'gte_world',
          generator=('gate_model.py', 'make_model'), supersample=False),
    Asset('china-art-museum', 'models/china-art-museum', 'model.npz',
          'china-art-museum', 'cam_', 'cam_tiles', 'china-art-museum.nml', 'cam_world',
          generator=('model.py', 'generate_model'), supersample=False),
    Asset('zhencheng-lou', 'models/zhencheng-lou', 'model.npz',
          'zhencheng-lou', 'zcl_', 'zcl_tiles', 'zhencheng-lou.nml', 'zcl_world',
          generator=('model.py', 'generate_model')),
    Asset('harbin-saint-sophia', 'models/harbin-saint-sophia', 'model.npz',
          'harbin-saint-sophia', 'sophia_', 'sophia_tiles', 'harbin-saint-sophia.nml', 'sophia_world',
          generator=('sophia_model.py', 'generate_model'), supersample=False),
    Asset('beijing-national-stadium', 'models/beijing-national-stadium', 'model.npz',
          'beijing-national-stadium', 'bns_', 'bns_tiles', 'beijing-national-stadium.nml', 'bns_world',
          generator=('stadium_model.py', 'generate_model'), supersample=False),
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package_metadata():
    """Read the project's version expression from its canonical NML header."""
    header = (PACKAGE_SOURCE / 'grf.nml').read_text(encoding='utf-8-sig')
    major, minor, patch = map(int, re.search(
        r'^\s*version: \((\d+) << 16\) \| \((\d+) << 8\) \| (\d+);', header, re.M).groups())
    return dict(project_version=f'{major}.{minor}.{patch}',
                grfid=re.search(r'^\s*grfid: "([^"]+)";', header, re.M).group(1),
                grf_version=(major << 16) | (minor << 8) | patch,
                min_compatible_version=int(re.search(
                    r'^\s*min_compatible_version: (\d+);', header, re.M).group(1)))


def adapter(asset):
    spec = importlib.util.spec_from_file_location('current_' + asset.name, ASSETS / asset.source / 'renderer.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DENSITY_ENV = 'OPRL_DENSITY'     # 生成器导入时读取；必须在 exec_module 之前设好
REFINE_SIGMA = .5                # 升采样时占据场的平滑半径（体素）
REFINE_LEVEL = .45               # 等值面阈值：0.5 会把 1 体素级细结构（塔尖/天线）整条吃掉


def refine_density(volume, density, sigma=REFINE_SIGMA, level=REFINE_LEVEL):
    """把低密度体素模型升采样 density 倍（没有程序化生成器的模型用）。

    占据场先做高斯平滑再取等值面，得到亚体素的圆润轮廓；材料取最近的
    非空体素（空洞一并填补）。阈值取 0.45 而非 0.5：实测东方明珠的塔尖
    模糊值只有 0.55~0.62，插值后按 0.5 会被整段削掉；0.45 下零丢失、
    仅多出约 0.3% 体素（视觉上相当于外扩 0.05 体素）。
    """
    if density == 1:
        return volume
    from scipy import ndimage
    occupied = volume != 0
    stretch = lambda a: np.repeat(np.repeat(np.repeat(a, density, 0), density, 1), density, 2)
    if not occupied.any():
        return stretch(volume)
    nearest = volume[tuple(ndimage.distance_transform_edt(
        ~occupied, return_distances=False, return_indices=True))]
    coarse = ndimage.gaussian_filter(occupied.astype(np.float32), sigma)
    # 直接在细网格上平滑、不经过 ndimage.zoom —— zoom 的采样点相对粗体素中心
    # 有半格偏移，会把细薄的材质带削掉（实测材料 5 掉 1.4 个百分点）。最近邻放大
    # 再按同倍半径平滑，结果与粗网格等价且天然对齐。
    field = ndimage.gaussian_filter(stretch(occupied).astype(np.float32), sigma * density)
    mask = (field >= level) | stretch(occupied & (coarse < level))
    # 材料：原始体素的材料精确放大，只有新长出来的体素才用最近邻材料补。
    base, fill = stretch(volume), stretch(nearest)
    material = np.where(base != 0, base, fill)
    return np.where(mask, material, 0).astype(volume.dtype)


def load_inputs(asset, density):
    """按密度取得渲染输入：带生成器的按密度重建，其余由已存模型升采样。"""
    source = ASSETS / asset.source
    if density > 1 and asset.generator is not None:
        module_file, entry = asset.generator
        os.environ[DENSITY_ENV] = str(density)
        try:
            spec = importlib.util.spec_from_file_location(f'dense_{asset.name}', source / module_file)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            built = getattr(module, entry)()
        finally:
            os.environ.pop(DENSITY_ENV, None)
        print(f'{asset.name}: regenerated at density {density} -> {built.shape}', flush=True)
        return {asset.model_keys[0]: built}
    with np.load(source / asset.model) as loaded:
        inputs = {key: loaded[key] for key in asset.model_keys}
    if density > 1:
        if asset.refiner is not None:
            # 有解析重建器：4x 用重建几何，1x 仍然用上面的 npz（逐像素不变）
            module_file, entry = asset.refiner
            spec = importlib.util.spec_from_file_location(f'refine_{asset.name}', source / module_file)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            built = getattr(module, entry)(inputs, density)
            if not isinstance(built, dict):
                built = {asset.model_keys[0]: built}
            inputs = built
            print(f'{asset.name}: analytically rebuilt at density {density} -> '
                  f'{list(inputs.values())[0].shape}', flush=True)
        else:
            inputs = {key: refine_density(value, density) for key, value in inputs.items()}
            print(f'{asset.name}: upsampled at density {density} -> '
                  f'{list(inputs.values())[0].shape}', flush=True)
    return inputs


def write_package_roots(package):
    """Write the object-only and town-industry root NML files from current fragments."""
    def read(name):
        return (package / name).read_text(encoding='utf-8-sig')
    assets = '\n\n'.join(read(name) for name in ASSET_FRAGMENTS)
    common = '\n\n'.join([read('plaza.nml'), assets])
    (package / 'oriental-pearl.nml').write_text(
        read('grf.nml') + '\n\n' + common, encoding='utf-8')
    (package / 'oriental-pearl-industry.nml').write_text(
        read('grf-industry.nml') + '\n\n' + common + '\n\n' + read('industries.nml'),
        encoding='utf-8')


def copy_package(output, preserve=False):
    """Copy package source fragments and write both root NML files.

    preserve=True (used with --only): keep fragments and sprite files already
    generated in the output package, then rebuild both root NML files.
    """
    package = output / 'grf'
    package.mkdir(parents=True, exist_ok=True)
    for name in FRAGMENTS:
        dst = package / name
        if preserve and dst.exists():
            continue
        shutil.copy2(PACKAGE_SOURCE / name, dst)
    shutil.copytree(PACKAGE_SOURCE / 'lang', package / 'lang', dirs_exist_ok=True)
    shutil.copy2(PACKAGE_SOURCE / 'LICENSE', package / 'LICENSE')
    write_package_roots(package)
    return package

def menu_graphics(asset, composed, view, package, zoom=1):
    """购买菜单图标。

    zoom==1 定义 spriteset + spritelayout；zoom>1 只追加 alternative_sprites，
    尺寸/偏移随倍率等比，所以 4x 菜单是真的从 4x 渲染图缩下来的，不是放大的 1x。
    """
    im = Image.fromarray(composed)
    im = im.crop(im.getbbox())
    menu = asset.menu
    scale = menu.scale
    if scale is None:
        max_w, max_h = menu.max_size[0] * zoom, menu.max_size[1] * zoom
        scale = min(max_w / im.width, max_h / im.height)
        if not menu.allow_upscale:
            scale = min(scale, 1)
    pixels = purchase_pixels(composed, scale)
    height, width = pixels.shape
    baseline = None if menu.baseline is None else menu.baseline * zoom
    yoffset = -height // 2 if baseline is None else -height + baseline
    filename = menu.filename.format(view=view)
    name = f'{asset.prefix}menu_{view}'
    sub = '' if zoom == 1 else f'{zoom}x/'
    path = f'sprites/{asset.folder}/{sub}{filename}'
    lines = write_sprite(package, path, name, pixels, (-width // 2, yoffset), zoom)
    if zoom == 1:
        lines += [f'spritelayout {asset.prefix}menu_layout_{view} {{', '    ground { sprite: 0; }',
                  f'    building {{ sprite: {name}; zextent: {height}; }}', '}']
    return lines


def check_records(asset, records):
    old = json.loads((REFERENCE / asset.name / 'sprite_offsets.json').read_text())
    expected = {r['file']: r for r in old}
    assert len(records) == len(expected)
    for rec in records:
        before = expected[rec['file']]
        for key in ('view', 'tile', 'kind', 'width', 'height', 'xoffset', 'yoffset'):
            assert rec[key] == before[key], (asset.name, rec['file'], key)
        if asset.bands:
            for key in ('zoffset', 'zextent', 'source_rectangle'):
                assert rec[key] == before[key], (asset.name, rec['file'], key)


SUPERSAMPLE = 2   # 4x 精灵先按 2 倍像素渲染再按众数降采样（抗亚体素锯齿）


def _downsample_arrays(arrays, ss):
    """按 ss×ss 分块降采样；每块取出现次数最多的调色板索引，
    并统一用同一个样本取值，保证 ground/building/xyz/bo 与 composed 一致。

    为什么必须做：体素密度提到 4~6 后，一个屏幕像素只覆盖 0.5~1 个体素，
    体素台阶的朝向（法线）逐像素跳变，直接渲染会出现满墙的细密麻点
    （2026-11-21 实测）。众数降采样把 2×2 个样本压成一个，边缘仍是硬边，
    但台阶噪声基本消失。
    """
    if ss == 1:
        return arrays
    ground, go, building, bo, composed, xyz, hit, origin, tiles = arrays
    H, W = composed.shape
    h, w = H // ss, W // ss

    def blocks(a):
        extra = a.shape[2:]
        b = a.reshape(h, ss, w, ss, *extra)
        axes = (0, 2, 1, 3) + tuple(range(4, 4 + len(extra)))
        return b.transpose(axes).reshape((h, w, ss * ss) + extra)

    vals = blocks(composed)
    best = vals[:, :, 0].copy()
    bestn = np.zeros((h, w), np.int8)
    for i in range(ss * ss):
        vi = vals[:, :, i]
        cnt = np.zeros((h, w), np.int8)
        for j in range(ss * ss):
            cnt += (vals[:, :, j] == vi)
        sel = cnt > bestn
        best = np.where(sel, vi, best)
        bestn = np.where(sel, cnt, bestn)
    idx = np.zeros((h, w), np.intp)
    done = np.zeros((h, w), bool)
    for i in range(ss * ss):
        m = (~done) & (vals[:, :, i] == best)
        idx[m] = i
        done |= m

    def take(a):
        b = blocks(a)
        ii = idx[:, :, None] if a.ndim == 2 else idx[:, :, None, None]
        return np.take_along_axis(b, ii, axis=2)[:, :, 0]

    return (take(ground), take(go), take(building), take(bo), take(composed),
            take(xyz), take(hit).astype(bool),
            (origin[0] // ss, origin[1] // ss), tiles)


def extra_zoom_tiles(asset, package, density, lighting, wanted_by_view):
    """以 EXTRA_ZOOM 倍率 + density 密度的模型重渲染，追加 alternative_sprites 记录。

    渲染器在导入时固化 canvas / origin / SCALE，所以每次换倍率都要重设并重新导入。
    wanted_by_view 是 1x 各视图实际导出的 (tx, ty, kind) 集合，4x 必须严格对齐。
    """
    ss = SUPERSAMPLE if asset.supersample else 1
    plaza_material.set_density(density)
    plaza_material.set_zoom(EXTRA_ZOOM * ss)
    try:
        module = adapter(asset)
        inputs = load_inputs(asset, density)
        lines, tile_records = [], []
        for view in range(4):
            arrays_hi = module.render(view=view, lighting=lighting, **inputs)
            # 32bpp：先按 ss×ss 平均降采样成 RGBA（边缘半透明 AA、内部连续颜色），
            # 几何仍走原来的众数降采样数组（保证切片/偏移与 1x 对齐）。
            rgba_g = rgba_downsample(arrays_hi[0], ss)
            rgba_b = rgba_downsample(arrays_hi[2], ss)
            arrays = _downsample_arrays(arrays_hi, ss)
            del arrays_hi
            add_world_grain(rgba_b, arrays[5], amp=0.014, scale=0.30, seed=view * 13 + 7)
            add_screen_grain(rgba_g, 0.008, seed=view * 11 + 3)
            rgba_layers = {'g': rgba_g, 'b': rgba_b}
            # 降采样后回到 4x 坐标系再切片：tile_anchor / zoffset 都按当前 ZOOM 算
            plaza_material.set_zoom(EXTRA_ZOOM)
            view_lines, view_records = export_tiles(
                package, asset.folder, arrays, view, asset.prefix, asset.tile_switch,
                asset.bands, zoom=EXTRA_ZOOM, wanted=wanted_by_view[view],
                rgba_layers=rgba_layers)
            lines += view_lines
            tile_records += view_records
            # 购买菜单图标也补 4x：composed 是 4x 渲染结果，用同一个 scale 缩下来
            lines += menu_graphics(asset, arrays[4], view, package, EXTRA_ZOOM)
            plaza_material.set_zoom(EXTRA_ZOOM * ss)   # 下一视图仍按同样倍率渲染
        return lines, tile_records
    finally:
        plaza_material.set_density(1)
        plaza_material.set_zoom(1)


def render_asset(asset, output, package, verify, lighting=DEFAULT_SCENE, extra_zoom=False, density=1):
    density = asset.density or density    # 每个模型可单独提高体素密度
    source = ASSETS / asset.source
    model_path = source / asset.model
    # 1x 一律用仓库里的原始模型 + 原生倍率：作者调好的 1x 画面逐像素保留
    plaza_material.set_density(1)
    plaza_material.set_zoom(1)
    module = adapter(asset)
    inputs = load_inputs(asset, 1)
    lines, records, views = [], [], []
    for view in range(4):
        arrays = module.render(view=view, lighting=lighting, **inputs)
        ground, go, building, bo, composed, xyz, hit, origin, tiles = arrays
        save_render(arrays, output / asset.name, view)
        save_p(composed, package / f'sprites/{asset.folder}/view{view}-1x-8bpp.png')
        lines += menu_graphics(asset, composed, view, package)
        tile_lines, tile_records = export_tiles(
            package, asset.folder, arrays, view, asset.prefix, asset.tile_switch, asset.bands)
        lines += tile_lines
        records += tile_records
        if verify:
            with np.load(REFERENCE / asset.name / f'render-view{view}.npz') as before:
                for key, value in zip(RESULT_KEYS, arrays):
                    if key in before:
                        assert np.array_equal(value, before[key]), (asset.name, view, key)
        assert np.count_nonzero(ground) == tiles[0] * tiles[1] * 1024
        l, t, r, b = Image.fromarray(composed).getbbox()
        assert 0 < l < r < composed.shape[1] and 0 < t < b < composed.shape[0]
        views.append(dict(view=view, tiles=list(tiles), recomposition_exact=True,
                          existing_arrays_equal=True if verify else None))
        print(f'{asset.name} view {view}: rendered, exported and reassembled', flush=True)
    if extra_zoom:
        wanted = {v: {(rec['tile'][0], rec['tile'][1], rec['kind'])
                      for rec in records if rec['view'] == v} for v in range(4)}
        zoom_lines, zoom_records = extra_zoom_tiles(asset, package, density, lighting, wanted)
        lines += zoom_lines
        (output / asset.name / 'sprite_offsets_4x.json').write_text(
            json.dumps(zoom_records, indent=2), encoding='utf-8')
        print(f'{asset.name}: {EXTRA_ZOOM}x extra-zoom slices exported', flush=True)
    if verify:
        check_records(asset, records)
    fragment_path = package / asset.fragment
    original = fragment_path.read_text(encoding='utf-8-sig')
    marker = f'switch (FEAT_OBJECTS, SELF, {asset.footer}, view)'
    updated = '\n'.join(lines) + '\n' + original[original.index(marker):]
    fragment_path.write_text(updated, encoding='utf-8')
    (output / asset.name / 'sprite_offsets.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    return dict(name=asset.name, model=str(model_path), model_sha256=sha(model_path), views=views,
                slice_offsets_equal=True if verify else None, slices=len(records))


def plaza_prop(kind, density):
    """道具模型按密度**重建**（不是 np.repeat 放大）：40 体素/格 → 40*density。

    np.repeat 只是把每个体素抻成 d×d×d 的同色块，几何台阶一点没变；
    用 make_model(kind, density) 重算，树冠球面、长椅圆角才是真的细。
    """
    return export_plaza.make_model(kind, density)


def render_plaza(output, package, verify, lighting=DEFAULT_SCENE, extra_zoom=False, density=1):
    records, graphics, extra, checked = [], [], [], 0
    destination = output / 'plaza'
    destination.mkdir(parents=True, exist_ok=True)
    # 1x 道具同样用原生密度与倍率
    plaza_material.set_density(1)
    plaza_material.set_zoom(1)
    for kind in export_plaza.KINDS:
        model = plaza_prop(kind, 1)
        for view in range(export_plaza.VIEWS[kind]):
            ground, building = export_plaza.render(model, kind, view, lighting=lighting)
            composed = np.where(building != 0, building, ground)
            if verify:
                with np.load(REFERENCE / f'plaza/{kind}-{view}.npz') as before:
                    assert np.array_equal(ground, before['ground']), (kind, view, 'ground')
                    assert np.array_equal(building, before['building']), (kind, view, 'building')
                checked += 1
            save_p(composed, package / f'sprites/plaza/{kind}-v{view}.png')
            save_p(composed, destination / f'{kind}-v{view}.png')
            for layer, array in [('g', ground), ('b', building)]:
                pixels, offset, rectangle = crop(array, array != 0, export_plaza.origin())
                path = f'sprites/plaza/{kind}-{layer}-v{view}.png'
                name = f'plaza_{kind}_{layer}_{view}'
                graphics.append((name, write_sprite(package, path, name, pixels, offset)))
                records.append(dict(kind=kind, view=view, layer=layer, file=path,
                                    width=pixels.shape[1], height=pixels.shape[0],
                                    xoffset=offset[0], yoffset=offset[1]))
            # Current 1x1 prop NML layout and IDs are preserved in the package.
    if extra_zoom:
        plaza_material.set_density(density)
        plaza_material.set_zoom(EXTRA_ZOOM)
        try:
            for kind in export_plaza.KINDS:
                model = plaza_prop(kind, density)
                for view in range(export_plaza.VIEWS[kind]):
                    ground, building = export_plaza.render(model, kind, view, lighting=lighting)
                    for layer, array in [('g', ground), ('b', building)]:
                        pixels, offset, rectangle = crop(array, array != 0, export_plaza.origin())
                        path = f'sprites/plaza/{EXTRA_ZOOM}x/{kind}-{layer}-v{view}.png'
                        name = f'plaza_{kind}_{layer}_{view}'
                        extra.append((name, write_sprite(package, path, name, pixels, offset, EXTRA_ZOOM)))
        finally:
            plaza_material.set_density(1)
            plaza_material.set_zoom(1)
    if verify:
        expected = json.loads((REFERENCE / 'plaza/sprite_offsets.json').read_text())
        for after, before in zip(records, expected, strict=True):
            for key, value in after.items():
                assert value == before[key], (key, after['file'])
    # Replace each declaration; this also supports changed sprite bounds after lighting work.
    # Extra-zoom variants are appended directly after the spriteset they extend.
    import re
    fragment = package / 'plaza.nml'
    original = fragment.read_text(encoding='utf-8-sig')
    updated = original
    extra_by_name = {name: lines for name, lines in extra}
    for name, lines in graphics:
        declaration = '\n'.join(lines)
        if name in extra_by_name:
            declaration += '\n' + '\n'.join(extra_by_name[name])
        updated, count = re.subn(r'spriteset\(' + name + r',.*?\n\}', lambda _: declaration, updated, count=1, flags=re.S)
        assert count == 1, name
    fragment.write_text(updated, encoding='utf-8')
    (destination / 'sprite_offsets.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    print(f'plaza: 17 views rendered through the shared core'
          + (f' (+{EXTRA_ZOOM}x extra zoom)' if extra_zoom else ''), flush=True)
    return dict(name='plaza', views=17, existing_arrays_checked=checked)


def load_renderer(source):
    spec = importlib.util.spec_from_file_location('current_' + source.name, source / 'renderer.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def landmark_titles():
    language = (PACKAGE_SOURCE / 'lang/simplified_chinese.lng').read_text(encoding='utf-8-sig')
    labels = dict(re.findall(r'^(STR_\w+)\s*:(.*)$', language, re.M))
    titles = {}
    for asset in CURRENT:
        definition = (PACKAGE_SOURCE / asset.fragment).read_text(encoding='utf-8-sig')
        key = definition.split('name: string(', 1)[1].split(')', 1)[0]
        titles[asset.folder] = labels[key].strip()
    return titles


def native_board(items):
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 15)
    widths = [max(im.width, round(font.getlength(title))) + 20 for im, _, title in items]
    baseline = 12 + max(anchor for _, anchor, _ in items)
    bottom = baseline + max(im.height - anchor for im, anchor, _ in items)
    board = Image.new('RGB', (sum(widths), bottom + 38), '#22313b')
    draw = ImageDraw.Draw(board)
    draw.line((6, baseline, board.width - 6, baseline), fill='#40525c')
    left = 0
    for (im, anchor, title), width in zip(items, widths):
        board.paste(im, (left + (width - im.width) // 2, baseline - anchor), im)
        draw.text((left + width // 2, bottom + 8), title, font=font, fill='#edf1ed', anchor='mt')
        left += width
    return board


def native_picture(pixels, origin, tiles):
    image = Image.fromarray(np.dstack((PALETTE[pixels], (pixels != 0).astype(np.uint8) * 255)))
    box = image.getbbox()
    baseline = int(origin[1] + 8 * sum(tiles)) - box[1]
    return image.crop(box), baseline


def comparison_board(output):
    titles = {
        'pearl': '东方明珠', 'tiananmen': '天安门', 'temple': '天坛',
        'water-cube': '水立方', 'xian-bell-tower': '西安钟楼', 'canton-tower': '广州塔',
        'xinghai-square': '星海广场', 'yellow-crane-tower': '黄鹤楼',
        'gate-to-the-east': '东方之门', 'china-art-museum': '中华艺术宫',
        'zhencheng-lou': '振成楼', 'harbin-saint-sophia': '哈尔滨圣索菲亚教堂',
        'beijing-national-stadium': '鸟巢',
    }
    items = []
    for asset in CURRENT:
        with Image.open(output / asset.name / 'view0-1x-8bpp.png') as im:
            im = im.convert('RGBA')
            items.append((im.crop(im.getbbox()), titles.get(asset.name, asset.name)))
    for kind, title in (('walkers', '散步人群'), ('meeting', '结伴人群'),
                        ('bench', '长椅'), ('tree', '树池')):
        with Image.open(output / 'plaza' / f'{kind}-v0.png') as im:
            im = im.convert('RGBA')
            items.append((im.crop(im.getbbox()), title))
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 15)
    widths = [max(im.width, round(font.getlength(title))) + 20 for im, title in items]
    width = sum(widths)
    baseline = 12 + max(im.height for im, _ in items)
    bottom = baseline + 40
    board = Image.new('RGB', (width, bottom), '#202a33')
    draw = ImageDraw.Draw(board)
    draw.text((10, 4), '公共渲染管线 · 原生 1×', font=font, fill='#eff1ed')
    left = 0
    for (im, title), w in zip(items, widths):
        board.paste(im, (left + (w - im.width) // 2, baseline - im.height), im)
        draw.text((left + w // 2, bottom - 22), title, font=font, fill='#b5c7cd', anchor='mt')
        left += w
    board.save(output / 'comparison-1x.png')
    board.resize((board.width * 2, board.height * 2), Image.Resampling.NEAREST).save(output / 'comparison-2x-nearest.png')

def build(output, verify=False, compile_package=False, *, lighting=DEFAULT_SCENE, comparison=True,
          extra_zoom=False, density=1, only=None, compile_only=False):
    output = Path(output).resolve()
    # CLI output must stay separate from source assets, drafts and release records.
    for protected in (ASSETS, ASSETS.parent / 'drafts', ASSETS.parent / 'releases', ASSETS.parent / 'archive'):
        assert not output.is_relative_to(protected) and not protected.is_relative_to(output), output
    output.mkdir(parents=True, exist_ok=True)
    source_hashes = {p: sha(p) for folder in (ROOT, PACKAGE_SOURCE, REFERENCE, *(ASSETS / a.source for a in CURRENT))
                     for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    package = copy_package(output, preserve=bool(only) or compile_only)
    # --only：只重渲染指定资产，其余沿用输出目录里已有的精灵（内存吃紧时
    # 一个资产一个进程跑，避免 16GB 机器在大模型上 commit 耗尽）。
    if compile_only:
        print('compile-only: reuse existing sprites/fragments in output', flush=True)
        reports = []
    else:
        todo = [a for a in CURRENT if not only or a.name in only]
        if only:
            print('only: ' + ', '.join(only), flush=True)
        reports = [render_asset(asset, output, package, verify, lighting, extra_zoom, density)
                   for asset in todo]
        if not only or 'plaza' in only:
            reports.append(render_plaza(output, package, verify, lighting, extra_zoom, density))
        if comparison:
            comparison_board(output)
    pngs = list((package / 'sprites').rglob('*.png'))
    if verify:
        expected = json.loads((REFERENCE / 'package-pixels.json').read_text())
        assert {p.relative_to(package).as_posix() for p in pngs} == expected.keys()
    for path in pngs:
        rel = path.relative_to(package).as_posix()
        is_4x = '/4x/' in f'/{rel}'
        if is_4x:
            validate_rgba(path)
        else:
            validate_png(path)
        if verify and not is_4x:
            pixels = hashlib.sha256(np.array(Image.open(path)).tobytes()).hexdigest()
            assert pixels == expected[rel], path
    write_package_roots(package)
    compilation = None
    if compile_package:
        compilation = {}
        for variant, stem in (('object', 'oriental-pearl'),
                              ('industry', 'oriental-pearl-industry')):
            run = compile_grf(package, stem)
            grf_path = package / f'{stem}.grf'
            md5_path = package / f'{stem}.md5'
            compilation[variant] = dict(
                exit_code=run.returncode, grf=str(grf_path),
                sha256=sha(grf_path), md5=md5_path.read_text().strip(),
                log=f'compile-{stem}.log', output=(run.stdout + run.stderr).strip())
            print(run.stdout + run.stderr, flush=True)
    for path, digest in source_hashes.items():
        assert sha(path) == digest, path
    report = dict(**package_metadata(), renderer='render_core.py',
                  baseline_acceptance=json.loads((REFERENCE / 'acceptance.json').read_text(encoding='utf-8')) if verify else None,
                  lighting_settings=dict(sun=SUN_VECTOR.tolist(), **asdict(lighting)),
                  assets=reports,
                  palette_pngs_checked=len(pngs), all_package_pngs_equal=True if verify else None,
                  source_assets_unchanged=True, compilation=compilation, in_game_tested=False)
    (output / 'validation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--verify-existing', action='store_true', help='Require active pixels, render arrays and offsets to match the fixed reference')
    parser.add_argument('--compile', action='store_true', dest='compile_package')
    parser.add_argument('--no-comparison', action='store_false', dest='comparison',
                        help='Skip the comparison board and its Windows font dependency')
    parser.add_argument('--extra-zoom', action='store_true',
                        help='Also export 4x extrazoom sprites as alternative_sprites')
    parser.add_argument('--density', type=int, default=1,
                        help='Voxel density of the models (1 = 40 voxels/tile, 4 = 160)')
    parser.add_argument('--only', default=None,
                        help='Comma separated asset names to (re)render into an existing output')
    parser.add_argument('--compile-only', action='store_true',
                        help='Reuse existing rendered sprites/fragments and compile the package')
    args = parser.parse_args()
    only = [x for x in args.only.split(',') if x] if args.only else None
    build(args.output, args.verify_existing, args.compile_package, comparison=args.comparison,
          extra_zoom=args.extra_zoom, density=args.density, only=only,
          compile_only=args.compile_only)

