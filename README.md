# Chinese Landmarks — 4x 32bpp extrazoom fork

基于上游 [dramadeveloper/Chinese-Landmarks](https://github.com/dramadeveloper/Chinese-Landmarks)
v0.1.0（GPL-2.0）的 4x extrazoom 高清分支。

## 本分支内容

- 全包 32bpp 4x extrazoom：1050 个 4x 精灵全部为 32bpp RGBA `alternative_sprites`
  （`ZOOM_LEVEL_IN_4X`），1x 精灵保持原始 8bpp 调色板并逐字节不变。
- 4x 2× 超采样 + alpha 加权降采样抗锯齿，RGBA 边缘像素按瓦片唯一归属，
  半透明轮廓不会在切片时被众数 mask 丢弃。
- 4× 体素密度重建（`--density 4` 起）与 3 个手工模型的解析细化：
  - 东方明珠：解析椭球球体 + 解析圆柱三层底座 + 解析圆柱斜撑/节点小球；
  - 天坛：解析同心圆台/汉白玉栏杆（逐根望柱）+ 解析屋面法线；
  - 天安门：解析半圆券门与白石券脸、深色拱腹、二次曲线金水河、
    实拍比例毛主席像（正面外挂片，压在主门白券脸之上，调色板索引像）。
- 全资产构建 + 4x 说明见 `BUILD.txt`。
- 城镇工业与供需系统：九座地标同时注册为 `FEAT_INDUSTRIES` 城镇工业，详见下文
  “城镇工业版（2026-12-19）”与“送货 OR 增益（2026-12-20）”。

## 构建

```bash
python -m pip install -r requirements.txt
python -B assets/chinese-landmarks/render_assets.py --no-comparison --compile --extra-zoom --density 4
```

按资产增量重建（16 GB 内存机器推荐）：

```bash
python -B assets/chinese-landmarks/render_assets.py --output build/final32 --only oriental-pearl --extra-zoom --compile --no-comparison --density 5
```

每个资产可单独指定密度：东方明珠 5、天安门 5、天坛 6，其余程序化模型 4。
1x 渲染始终使用仓库内原始 `model.npz` 与 `--density 1`，所以 1x 输出不受重建影响。

## 发布文件

- `dist-4x/oriental-pearl-32bpp.grf`：完整 32bpp 4x 包（1x 1103 PNG + 4x 1050 PNG）。
- `dist-4x/oriental-pearl-4x.grf`：同一份完整包的副本，文件名兼容旧安装脚本。

本分支 GRF（含九座地标城镇工业与供需系统）：23,169,188 B，SHA-256
`6852d64283848ee21ec81ca20586e2f9a0b1e09ecea2b0721318d47f3807ee20`，
data-section MD5 `2186D167BD01030D2C13E088610679B0`。

安装：将 `oriental-pearl-32bpp.grf` 放入 OpenTTD 的 `newgrf/` 目录，并在配置的
`[newgrf]` 段登记 `4F50524C|2186D167BD01030D2C13E088610679B0|oriental-pearl-32bpp.grf`。

## 许可与致谢

原项目及本分支的修改均按 **GNU GPL v2** 分发（见 `LICENSE`）。
模型与原始美术来自上游作者；4x 管线、体素重建与解析细化由 WengeLiu101 维护。

## 城镇工业版（2026-12-19）

九座地标在原有 `FEAT_OBJECTS` 物件之外，全部新增为城镇工业（`FEAT_INDUSTRIES`）：
每个地标一座独立工业类型、独立多格 layout（复用 view 0 的 4x 32bpp 地标分块精灵），
用 `IND_FLAG_BUILT_NEAR_TOWN` 在城镇附近生成，不覆盖任何原版工业，并带
`IND_FLAG_DO_NOT_FORCE_INSTANCE_AT_MAP_GENERATION`，可与其他工业 NewGRF 共存。
地图生成数量由游戏工业密度/自定义工业数量与各类型的 `prob_map_gen` 相对权重控制；
`prob_in_game: 0` 让它们只在地图生成时出现，不会在游戏中途随机新建。

| 地标 | 固定基础产出（每 256 tick） | 接受（需求） |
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

所有地标都同时需求并基础产出旅客与邮件；特定地标额外需求商品/贵重品，并固定产出
商品或贵重品。基础产出通过 `produce_256_ticks` 生产回调每 256 tick 输出固定数量，
完全不依赖玩家输入，也不受工业 production level 缩放，因此在零需求/零交付时仍持续产出，
玩家可以白手起家。
2026-12-19 在 OpenTTD 16.0-RC3 实测：9 类工业全部无输入运行两个月，第二个月
`GetLastMonthProduction` 均为正（旅客 48~102、邮件 12~32），且 9 类均接受旅客与邮件。

### 送货 OR 增益与固定基础产出（2026-12-20 修正）

在固定基础产出之外，玩家把地标接收的**任意一种**货物送抵地标（车站覆盖产业接收范围）时，
该种货物按其系数触发额外产出；不需要同时供给所有接受货物（OR 逻辑，可叠加）。
实现方式：`produce_256_ticks` 回调先在 switch 中用 `STORE_TEMP(incoming_cargo_waiting(...))`
捕获各输入库存，再进入 `produce(...)` 块同时完成输入扣除与额外产出计算；小数系数按 1/4 单位
折算，累计 4 单位触发 1 单位；与基础 256 tick 产出叠加，不替代基础产出，零输入时仍按固定基础值产出。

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

货物翻译表只用原版标准标签 `PASS, MAIL, GOOD, VALU`；地标工业 tile 带
`INDTILE_FLAG_ACCEPT_ALL`，接受货物由产业窗口显示并在车站覆盖的 tile 生效。
OpenTTD 产业窗口没有“OR”表示法，会把所有接受的货物类型都列在“需要：”下；这不代表必须全部供给。
平台按旧版 3 入 2 出产业规格解释时，第 4 个接收货物（贵重品）只显示名称、不显示库存；九个地标
已加 `IND_FLAG_LONG_CARGO_TYPE_LISTS`（CargoTypesUnlimited 多货种行为）。由于产业带有生产回调，
引擎默认会在“需要：”行显示“库存 N”；地标的 `cargo_subtype_display`（cb37）回调统一返回
`0x401`（CargoSuffixDisplay::None），因此四类接收货物都只显示名称、不显示库存数字。
生产回调每个周期仍会扣除实际送达的任意输入库存（数据层库存会消费，界面只是不展示）。

2026-12-20 在 OpenTTD 16.0-RC3 实测（巴士只运旅客，从另一地标运到东方明珠）：
无送货基线月 `P40 / M18 / V12`；开始送货后的两个月 `D1 P32/M20/V12`、`D2 P40/M26/V18`。
按东方明珠固定基础（每回调 4 旅客、2 邮件、1 贵重品）和 P 输出反推，D1 的 8 次回调基础应为
M16/V8（实际 M20/V12），D2 的 10 次回调基础应为 M20/V10（实际 M26/V18），邮件与贵重品均
因单独送达旅客而提升，验证了 OR 输入增益生效且基础产出未停。

### 建模完善（2026-12-19）

- 去除所有九座地标地面上的公共小人体素（六座程序化模型从生成器移除并重存
  `model.npz`；天安门模型清掉地面 m12/m13 小人，保留墙上旧画像/建筑细节）。
- 天安门两侧观礼台重做为平时状态：参考天安门固定观礼台的实拍与资料
  （1954 年建成的永久性北高南低阶梯平台，红色基座、白色栏杆；座椅只在
  阅兵/庆典前临时安放），改为无独立座椅的连续红色阶梯平台、五条白石
  楼梯分隔带、后沿/前沿/侧墙白石压顶。1x 与 4x 使用同一剖面
  （`tiananmen_refine._reviewing_stands`），4x 下不再用旧版灰白棋盘覆盖。
