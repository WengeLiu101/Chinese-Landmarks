# Chinese Landmarks — 4x 32bpp extrazoom fork (v0.1.2)

基于上游 [dramadeveloper/Chinese-Landmarks](https://github.com/dramadeveloper/Chinese-Landmarks)
**v0.1.2**（GPL-2.0）的全量更新分支。上游 v0.1.2 将地标扩展到 **13 座**并重写建模/渲染源码；
本分支在 v0.1.2 上保留并移植此前的高清/建模/工业做法：

- 原 9 座：东方明珠（上游已重写为 3×3）、天安门、天坛、水立方、西安钟楼、广州塔、
  星海广场、黄鹤楼、东方之门；
- v0.1.2 新增 4 座：中华艺术宫（5×5）、振成楼（4×4）、哈尔滨圣索菲亚教堂（3×3）、
  鸟巢/国家体育场（6×5）。

## 本分支内容

- **全量 13 座地标 + 广场道具 4x 32bpp extrazoom**：所有 4x 精灵为 32bpp RGBA
  `alternative_sprites`（`ZOOM_LEVEL_IN_4X`），1x 精灵保持 8bpp 调色板。
- 4x 抗锯齿：多数资产启用 2× 超采样 + alpha 加权降采样；大画幅/高体素资产（东方明珠、
  天安门、广州塔、东方之门、中华艺术宫、圣索菲亚、鸟巢）为控制 16GB 内存与构建时间设置
  `supersample=False`，仍输出 4x 32bpp RGBA。RGBA 边缘像素按瓦片唯一归属，避免切片丢边。
- 4×/5×/6× 体素密度重建：
  - 程序化模型（东方明珠、水立方、西安钟楼、广州塔、星海广场、黄鹤楼、东方之门、
    中华艺术宫、振成楼、圣索菲亚教堂、鸟巢）按密度重新生成几何（`OPRL_DENSITY`），
    而非把 1x 体素简单放大；
  - 天坛保留解析旋转体细化（同心圆台/汉白玉栏杆/屋面法线）；
  - 天安门保留解析 4x 细化（半圆券门与白石券脸、深色拱腹、金水河曲线、
    实拍比例毛主席像、瓦垄/砖缝/望柱，以及平时状态观礼台重做）。
- **去除地标模型地面上的公共小人体素**：v0.1.2 上游在各模型里加入的 8 类地面行人
  已从 13 座地标的 1x `model.npz` 与密度生成器中移除；广场道具（散步人群/结伴人群等）
  作为独立 `SHLM` 广场物件保留在 `plaza` 中。
- 天安门两侧观礼台重做为平时状态：无独立座椅的连续红色阶梯平台、五条白石楼梯分隔带、
  后沿/前沿/侧墙白石压顶；1x 与 4x 使用同一剖面。
- **两个独立 NewGRF**（同一套 4x 贴图与物件定义，二选一加载）：
  1. `dist-4x/oriental-pearl-32bpp.grf` — **原版贴图无功能物件版**（GRFID `OPRL`，版本 0.1.2）：
     13 座地标 + 广场物件，纯装饰对象，不含工业功能；
  2. `dist-4x/oriental-pearl-industry-32bpp.grf` — **带供需的城镇工业版**
     （GRFID `OPRI`，版本 0.1.2）：在同样物件之外，把 13 座地标全部注册为城镇工业
     （`FEAT_INDUSTRIES`），带固定基础产出与送货 OR 增益。
- 上游 v0.1.2 的新模型/渲染器全部移植到本分支的密度/倍率管线；
  `preview_landmark.py`、`export_plaza.py` 等辅助工具保留。

## 发布文件与安装

- `dist-4x/oriental-pearl-32bpp.grf` — 物件版 / 无工业功能
- `dist-4x/oriental-pearl-industry-32bpp.grf` — 城镇工业 + 供需版

两文件使用相同的物件 ID/物件定义，**不要同时加载两个**；按需二选一。安装时把相应
`.grf` 放入 OpenTTD 的 `newgrf/` 目录，并在 `openttd.cfg` 的 `[newgrf]` 段登记
（MD5 来自编译输出 `oriental-pearl.md5` / `oriental-pearl-industry.md5`）：

```ini
; 物件版
4F50524C|DDF4DF04F7CD2270D465DEF5A2D61606|oriental-pearl-32bpp.grf =
; 工业版
4F505249|F56D3C07F24C3B97D3471A60F558C1DC|oriental-pearl-industry-32bpp.grf =
```

本分支构建的完整产物（大小 / MD5 / SHA-256 见下节“构建产物”）。

## 构建

```bash
python -m pip install -r requirements.txt
python -B assets/chinese-landmarks/render_assets.py --no-comparison --compile --extra-zoom --density 4
```

结果在 `build/current/grf/`：

- `oriental-pearl.grf`（物件版，GRFID `OPRL`）
- `oriental-pearl-industry.grf`（工业版，GRFID `OPRI`）
- `oriental-pearl.md5` / `oriental-pearl-industry.md5`

把这两个 `.grf` 复制/改名为上面的发布文件名即可。`--no-comparison` 跳过对比图（不依赖
Windows 字体）；省略时会尝试用 `C:/Windows/Fonts/msyh.ttc` 生成 13 座地标对比图。

16 GB 内存机器建议按资产增量构建（每个进程只渲染一个资产）：

```bash
python -B assets/chinese-landmarks/render_assets.py --output build/final4x --only tiananmen \
  --extra-zoom --no-comparison --density 4
python -B assets/chinese-landmarks/render_assets.py --output build/final4x --compile-only \
  --no-comparison --density 4 --compile
```

最终 `--compile-only` 复用已渲染的片段/精灵，重建两个根 NML 并用 `nmlc` 分别编译两个变体。
每个资产的体素密度在 `CURRENT` 中指定：东方明珠 4、天安门 4、天坛 6，其余 4；1x 渲染始终
使用仓库内 `model.npz` 的 1x 模型（天坛/天安门另有保存好的细化 1x 模型），4x 才启用密度重建。

## 构建产物

| 文件 | 用途 | GRFID | 大小 | SHA-256 | data-section MD5 |
|---|---|---|---|---|---|
| `dist-4x/oriental-pearl-32bpp.grf` | 物件版（13 地标 + 5 广场物件，无工业功能） | `OPRL` | 26,523,791 B | `1adc7f9856081460261f4f3bc2509fda62c9b5c509a2ae8e9d845cdd15eef7e7` | `DDF4DF04F7CD2270D465DEF5A2D61606` |
| `dist-4x/oriental-pearl-industry-32bpp.grf` | 城镇工业 + 供需版（13 工业 + 205 工业 tile） | `OPRI` | 32,287,991 B | `d819c67694a8f303affa41675cf0dc78a5e28a960de2e605056208a34b46fa1a` | `F56D3C07F24C3B97D3471A60F558C1DC` |

- 两个 GRF 版本均为 `0.1.2`（GRF version field `258 = 0x0102`），`min_compatible_version = 14`。
- 精灵：1x 8bpp 1803 PNG + 4x 32bpp RGBA 1734 PNG（13 地标 + 广场；4x 含 1734 张
  `alternative_sprites` 记录，含菜单图标）。物件版 NML 编译出 3466 条 sprite 记录、18 个
  `FEAT_OBJECTS`；工业版另有 13 个 `FEAT_INDUSTRIES` 和 205 个 `FEAT_INDUSTRYTILES`。
- 编译日志：`build/final4x/grf/compile-oriental-pearl.log`、
  `compile-oriental-pearl-industry.log`；校验报告 `build/final4x/validation.json`。

## 建模与渲染说明（v0.1.2 更新）

### 4x/HD 渲染管线

- `plaza_material.py`：`ZOOM` / `DENSITY` / `px()`；`SCALE = BASE_SCALE * ZOOM / DENSITY`。
- `render_core.py`：`trace_model` 在密网格上采样/投影/阴影，再把逻辑坐标除回 40 体素/格
  的原生量纲供渲染器使用；`xyz_fine` 保留密网格索引供面/占据查询；`surface_shadow_scaled`
  给渲染器的外表面阴影调用做密度换算。
- `sprite_pipeline.py`：4x 32bpp RGBA 降采样、世界空间/屏幕空间颗粒、边缘层归属、
  `alternative_sprites(..., ZOOM_LEVEL_IN_4X, BIT_DEPTH_32BPP, ...)`，`export_tiles` 对 1x/4x
  同坐标切片；`compile_grf` 可编译任意 stem（物件版/工业版）。
- `render_assets.py`：13 个 `Asset` 定义、生成器/细化器/密度/超采样开关、按 `--only` 增量
  渲染、`--compile-only` 只编译，输出物件版与工业版两个根 NML。

### 13 地标建模配置摘要

| 资产 | 尺寸 | 密度 | 4x 模型来源 | 4x 细化/说明 |
|---|---|---|---|---|
| 东方明珠 | 3×3 | 4 | `pearl_model.py` 按密度生成 | 上游 v0.1.2 重写 3×3 模型，解析球面/柱/斜撑法线；去掉地面行人 |
| 天安门 | 8×4 | 4 | `tiananmen_refine.py` 解析重建 | 券门/券脸/画像/标语/金水河/瓦垄/望柱/观礼台平时化；去掉地面行人 |
| 天坛 | 2×2 | 6 | `temple_refine.py` 旋转体细化 | 同心圆台/栏杆/屋面法线；去人 |
| 水立方 | 4×4 | 4 | `water_cube_model.py` 按密度生成 | 去人 |
| 西安钟楼 | 3×3 | 4 | `xian_bell_tower_model.py` | 去人 |
| 广州塔 | 3×3 | 4 | `canton_tower_model.py` | 去人 |
| 星海广场 | 5×5 | 4 | `xinghai_model.py` | 去人 |
| 黄鹤楼 | 3×3 | 4 | `tower_model.py` | 去人 |
| 东方之门 | 4×3 | 4 | `gate_model.py` | 去人 |
| 中华艺术宫 | 5×5 | 4 | `china-art-museum/model.py` | 去人 |
| 振成楼 | 4×4 | 4 | `zhencheng-lou/model.py` | 去人 |
| 哈尔滨圣索菲亚教堂 | 3×3 | 4 | `harbin-saint-sophia/sophia_model.py` | 去人 |
| 鸟巢/国家体育场 | 6×5 | 4 | `beijing-national-stadium/stadium_model.py` | 去人 |

## 城镇工业版与供需系统

工业版把 13 座地标全部注册为独立城镇工业（`FEAT_INDUSTRIES`，`substitute:
INDUSTRYTYPE_TEMPERATE_FACTORY`），每座工业有匹配自身占地尺寸的多格 `tilelayout`，复用
对应地标 view 0 的 4x 32bpp 分块精灵。它不覆盖任何原版工业，带
`IND_FLAG_BUILT_NEAR_TOWN`、`IND_FLAG_DO_NOT_FORCE_INSTANCE_AT_MAP_GENERATION`，可与其他
工业 NewGRF 共存；`prob_in_game: 0` 让它们只在地图生成时按权重出现，不会在游戏中途随机新建。

### 固定基础产出与接受货物（每 256 tick）

| 地标 | 固定基础产出 | 接受（需求） |
|---|---|---|
| 东方明珠 | 旅客 4、邮件 2、贵重品 1 | 旅客、邮件、商品、贵重品 |
| 天安门 | 旅客 6、邮件 2 | 旅客、邮件、商品、贵重品 |
| 天坛 | 旅客 3、邮件 1、商品 1 | 旅客、邮件、商品、贵重品 |
| 水立方 | 旅客 4、邮件 1 | 旅客、邮件、商品、贵重品 |
| 西安钟楼 | 旅客 3、邮件 1、贵重品 1 | 旅客、邮件、商品、贵重品 |
| 广州塔 | 旅客 5、邮件 2、贵重品 1 | 旅客、邮件、商品、贵重品 |
| 星海广场 | 旅客 5、邮件 1 | 旅客、邮件、商品 |
| 黄鹤楼 | 旅客 3、邮件 1、商品 1 | 旅客、邮件、商品、贵重品 |
| 东方之门 | 旅客 4、邮件 1、贵重品 1 | 旅客、邮件、商品、贵重品 |
| 中华艺术宫 | 旅客 5、邮件 2、商品 1 | 旅客、邮件、商品、贵重品 |
| 振成楼 | 旅客 4、邮件 1、商品 1 | 旅客、邮件、商品 |
| 哈尔滨圣索菲亚教堂 | 旅客 4、邮件 1、贵重品 1 | 旅客、邮件、贵重品 |
| 鸟巢/国家体育场 | 旅客 6、邮件 2、商品 1 | 旅客、邮件、商品、贵重品 |

基础产出由 `produce_256_ticks` 回调固定输出，**不依赖玩家输入，也不受 production level
缩放**；零需求/零交付时仍持续产出，玩家可以白手起家。

### 送货 OR 增益

地标接收的**任意一种**货物送达（车站覆盖产业接收范围）时，该种货物按其系数触发额外产出；
不需要同时供给所有接受货物。所有输入系数按 1/4 单位折算，累计 4 单位触发 1 单位；
与固定基础产出叠加而非替代。`produce` 回调先以 `STORE_TEMP(incoming_cargo_waiting(...))`
捕获各输入库存，再在 `produce(...)` 块扣除输入并计算额外产出。

| 地标 | 输入 → 额外产出（每单位交付） |
|---|---|
| 东方明珠 | PASS→MAIL 0.25 + VALU 0.25；MAIL→PASS 0.25；GOOD→PASS 0.25 + VALU 0.25；VALU→PASS 0.5 |
| 天安门 | PASS→MAIL 0.25；MAIL→PASS 0.25；GOOD→PASS 0.5；VALU→PASS 0.25 + MAIL 0.25 |
| 天坛 | PASS→MAIL 0.25 + GOOD 0.25；MAIL→PASS 0.25；GOOD→PASS 0.5；VALU→PASS 0.25 + GOOD 0.25 |
| 水立方 | PASS→MAIL 0.25；MAIL→PASS 0.25；GOOD→PASS 0.5；VALU→PASS 0.25 + MAIL 0.25 |
| 西安钟楼 | PASS→MAIL 0.25 + VALU 0.25；MAIL→PASS 0.25；GOOD→PASS 0.25 + VALU 0.25；VALU→PASS 0.5 |
| 广州塔 | PASS→MAIL 0.25 + VALU 0.25；MAIL→PASS 0.25；GOOD→PASS 0.25 + VALU 0.25；VALU→PASS 0.5 |
| 星海广场 | PASS→MAIL 0.25；MAIL→PASS 0.25；GOOD→PASS 0.5 |
| 黄鹤楼 | PASS→MAIL 0.25 + GOOD 0.25；MAIL→PASS 0.25；GOOD→PASS 0.5；VALU→PASS 0.25 + GOOD 0.25 |
| 东方之门 | PASS→MAIL 0.25 + VALU 0.25；MAIL→PASS 0.25；GOOD→PASS 0.25 + VALU 0.25；VALU→PASS 0.5 |
| 中华艺术宫 | PASS→MAIL 0.25 + GOOD 0.25；MAIL→PASS 0.25；GOOD→PASS 0.5；VALU→PASS 0.25 + GOOD 0.25 |
| 振成楼 | PASS→MAIL 0.25 + GOOD 0.25；MAIL→PASS 0.25；GOOD→PASS 0.5 |
| 哈尔滨圣索菲亚教堂 | PASS→MAIL 0.25 + VALU 0.25；MAIL→PASS 0.25；VALU→PASS 0.5 |
| 鸟巢/国家体育场 | PASS→MAIL 0.25 + GOOD 0.25；MAIL→PASS 0.25；GOOD→PASS 0.5；VALU→PASS 0.25 + GOOD 0.25 |

货物翻译表只用原版标准标签 `PASS, MAIL, GOOD, VALU`；工业 tile 带 `INDTILE_FLAG_ACCEPT_ALL`。
OpenTTD 产业窗口没有“OR”表示法，会把所有接受的货物类型都列在“需要：”下，这不代表必须
全部供给。13 座地标都带 `IND_FLAG_LONG_CARGO_TYPE_LISTS`，并通过共享 `cargo_subtype_display`
（cb37）回调返回 `0x401`（`CargoSuffixDisplay::None`），因此产业窗口的接收货物只显示名称、
不显示库存数字；数据层库存仍会在每轮生产回调中扣除。

> 工业版在 v0.1.2 上做了编译/静态校验；完整实机供需回归请按上节方式加载工业版后测试
> （可复用此前 v0.1.0 分支的巴士送货验证方法）。物件版与工业版使用相同对象 ID，不能同时加载。

## 许可与致谢

原项目及本分支的修改均按 **GNU GPL v2** 分发（见 `LICENSE`）。
模型与原始美术来自上游作者；4x 管线、体素重建与解析细化由 WengeLiu101 维护。
