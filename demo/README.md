# FSR 演示站

把 FSR 生成式逆设计做成可以直接录屏演示的静态站：给目标频段标签 → 看生成模型输出的
S 参数曲线 → 确认后由逆模型给出物理参数，并在 FSR 结构图上揭晓。

## 为什么是预计算

录屏要求每一帧都确定。全部不确定性（GPU 推理、随机噪声）都压在离线阶段，运行时只剩
查表和绘图，不会录到卡顿或推理抖动。

## 跑起来

```bash
# 1. 一次性：把 4 个生成器跑成静态切片（需 GPU，约 1-2 小时，产出约 57 MB）
cd demo && python precompute.py

# 2. 回到仓库根目录起本地静态服务
cd .. && python -m http.server 8000
# 打开 http://localhost:8000/demo/
```

> 服务**必须**在仓库根目录起。`index.html` 用 `../figs/3_FSR.png` 引用结构图，
> 而 `http.server` 不服务根目录之外的路径 —— 在 `demo/` 里起服务，结构图会 404。

`data/` 已在 `.gitignore` 中 —— 它由 `precompute.py` 生成，不入库。

## 测试

```bash
python -m pytest tests/ -v     # Python 侧：格式、标签、模型、打分、往返
node --test                    # JS 侧：切片解析与标签规则（与 Python 交叉校验）
```

> Python 侧会加载全部 4 个模型到 GPU 上，因此跑得比较慢；`node --test` 不碰模型。

## 结构图标注位置

`app.js` 里的 `FSR_TAGS` 用百分比坐标把 7 个参数钉在 `../figs/3_FSR.png` 上。
这些百分比是相对**图像本身**的：`style.css` 里 `#fsr-figure` 设置了
`aspect-ratio: 6025 / 4506`（与 `figs/3_FSR.png` 一致）加 `margin: 0 auto`，所以这个
盒子就是图像实际画出来的位置。没有这个比例时，`object-fit: contain` 会把图像缩到
面板宽度约四分之一并居中，多数标签会落在空白背景上。

那张图标注很密，`app.js` 里的 **7 个坐标目前都是占位**，需要对着原图在录制分辨率下
做一次目测标定。盒子的形状由 CSS 比例钉死，所以只要窗口尺寸不变，标定结果就一直
有效 —— 标定之后不要再改窗口大小。

## 已知取舍

- 每次生成用**同一个固定噪声**（对齐 `plot_heatmap.py` 的做法），所以同一格点的曲线完全可复现。
- cGAN 的生成器**没有 S11 输出头**，只出 S21 和 AR；S11 由能量恒等式
  `sqrt(clip(1 - s21^2 - ar, 0, 1))` 反推（被裁到 `[0,1]`，不会出现虚数），
  与 CcGAN 对 S11 的定义一致。其余三个模型直接输出 S11。
- cDDPM 用 DDIM 20 步确定性采样（η=0）。
- **曲线是插值画出来的**：屏幕上的折线不是 141 段直线，而是穿过 141 个采样点的
  shape-preserving 三次样条（Fritsch–Carlson，与 SciPy `PchipInterpolator` 同款），
  每段再细分 8 份。所以每个采样点仍精确落在曲线上，且**任意一段都不会超出它两端
  的采样值**——平滑不会凭空造出模型没产生过的极值，也不会在陡峭的带边冲出 `[0,1]`。
  实测全量 36 片、376,968 条曲线、4.2 亿个重采样点，越界为 0。
  注意仍然成立的部分：两个采样点**之间**那段是渲染出来的，不是数据。
  （`plot.js` 里注释解释了为什么不能用「相邻斜率取平均」：那样在局部极值处切线
  会指向相反方向，曲线会先冲过峰值再回来。）
- 通带高亮用 `--pb` 蓝、吸收带高亮用 `--ab` 橙：S11／S21 标通带，AR 标吸收带。
- 曲线存为 uint8，精度 1/255 ≈ 0.004。参数与评分都是**从量化后的曲线**反推的，
  所以 `.bin` 文件内部完全自洽。
- 运行时**不依赖 sklearn**：`param_scaler_v3.pkl` 由 sklearn 1.5.1 序列化，当前环境
  1.7.2 会报 `InconsistentVersionWarning`，因此把 scaler 的仿射系数预先抽到了
  `scaler_v3.json`（`extract_scaler.py`，需 sklearn，只在需要重新导出时跑）。
  注意两边的键名不一样：pickle 里是 sklearn 的 `scale_` / `min_`，JSON 里是
  `scale` / `data_min`（还有 `data_max`）。反归一化是
  `physical = scaled * scale + data_min`。**JSON 里没有 `min_` 这个键。**
