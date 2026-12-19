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

本分支 GRF：18,902,313 B，SHA-256
`654688b54a04d604dfcac451dfb7e0f54196f9e207ee6578eb3be79a7357b4b6`，
data-section MD5 `986602563A6B6401402AB491E2DE0495`（与上游 OpenTTD 配置登记一致）。

安装：将 `oriental-pearl-32bpp.grf` 放入 OpenTTD 的 `newgrf/` 目录，并在配置的
`[newgrf]` 段登记 `4F50524C|986602563A6B6401402AB491E2DE0495|oriental-pearl-32bpp.grf`。

## 许可与致谢

原项目及本分支的修改均按 **GNU GPL v2** 分发（见 `LICENSE`）。
模型与原始美术来自上游作者；4x 管线、体素重建与解析细化由 WengeLiu101 维护。
