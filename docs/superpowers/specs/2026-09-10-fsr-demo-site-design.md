# FSR 生成式逆设计 · 演示站设计

**日期**：2026-09-10
**状态**：设计已确认，待写实施计划

---

## 1. 目标与非目标

### 目标

做一个**静态展示站**，用于做 PPT 和录演示视频。核心叙事只有一条：

> 给一个目标频段标签 → 生成模型给出对应的 S 参数曲线 → 确认满意 → 逆模型给出物理参数 → FSR 结构图上揭晓这些参数落在哪里。

### 非目标

- **不是**研究复现工具，不提供训练、评测、批量导出
- **不是**实时推理站，浏览器里不跑神经网络
- **不是**模型对比排行榜。热力图、FID、恢复率这些不进主界面
- 不做用户系统、不做后端 API、不做持久化

---

## 2. 架构

```
┌─ 离线（GPU，一次性）────────────────────────┐
│  demo/precompute.py                          │
│    4 个生成器 × 9 组带宽 × 71×71 网格         │
│    → demo/data/*.bin + manifest.json         │
└──────────────────────────────────────────────┘
                     ↓
┌─ 运行时（本地静态服务）──────────────────────┐
│  python -m http.server  →  demo/             │
│    index.html + app.js                       │
│    fetch() 拉当前切片 → 浏览器渲染曲线        │
└──────────────────────────────────────────────┘
```

**选型理由**：录屏要的是确定性 —— 每一帧的内容必须在录制前就固定住。预计算把全部不确定性（GPU 推理、随机噪声）压在离线阶段，运行时只剩查表和绘图，不会录到加载卡顿或推理抖动。

**明确否决的方案**：

| 方案 | 为什么不用 |
|---|---|
| ONNX-web 浏览器内实时推理 | 需要导出 4 个模型 + 逆模型到 ONNX，还要在 JS 里复刻 DDIM 采样循环。对一个只用于录屏的页面是过度设计 |
| Streamlit / Gradio | 服务端渲染，控件样式不可控，观感不像"专业工具"，且每次交互有网络往返 |

---

## 3. 模型与权重

四个生成器全部可选。

| 前端显示名 | 权重路径 | 生成器类 |
|---|---|---|
| cGAN | `model/cGAN_baseline/Generator_epoch30000.pth` | `Baseline_cGAN_Generator` |
| CcGAN-Hard | `sweep_0307/CcGAN_hard/model/Generator_epoch10000.pth` | `WCcGAN_Generator` |
| CcGAN-Soft | `sweep_0307/CcGAN_soft/model/Generator_epoch10000.pth` | `WCcGAN_Generator` |
| cDDPM | `sweep_0513/cDDPM_baseline/model/final.pth` | `UNet1D_CDDPM` + DDIM 20 步 |

逆模型与正模型走 `suffix="v3", input_mode="all"` 这一组（`code/train_inverse.py` / `code/train_tandem.py` 的默认值），均已实际加载验证：

| 角色 | 路径 | 状态 |
|---|---|---|
| 逆模型 | `v3_inverse_multibranch_resnet_FSR/model/inverse_multibranch_resnet_best_v3.pth` | 已验证，`InverseMultiBranchResNet(input_size=423, output_size=7)` 加载成功 |
| 参数 scaler | `v3_inverse_multibranch_resnet_FSR/model/param_scaler_v3.pkl` | 已验证，`MinMaxScaler`，7 特征 |
| 正模型（评分用） | `v3_forward_resnetmlp_FSR/model/forward_resnetmlp_best_v3.pth` | 冻结，用于 §4.6 自洽性打分 |

> **不要用 `pycode/select_low_error_id_ood_params_0331.py` 里的逆模型**。那是 0331 时期的旧管线，输入是 282 维（仅 S21+AR，`InverseMLPFSR`），与本次的 423 维 `input_mode=all` 不是同一套。照抄会得到一个静默错位的模型。

`param_scaler_v3.pkl` 的 `data_min_` / `data_max_` 即 Table I 的真实范围：

| 参数 | 下界 | 上界 |
|---|---|---|
| `d` | 0.20 | 0.60 |
| `diff_r` | 2.0 | 8.4 |
| `gap_sq` | 0.1 | 0.3 |
| `r_sq` | 4.0 | 6.0 |
| `r_sq_sm` | 0.2 | 1.8 |
| `t_sublayer` | 2.0 | 5.0 |
| `w_sq_sm` | 0.2 | 0.3 |

这从数据侧再次印证了 Table I 中 `d` 的范围（0.20–0.60）是完整且正确的。

**cDDPM 权重已确认**：使用 `sweep_0513/cDDPM_baseline/model/final.pth`，即 30000 epoch 的训练结果（用户确认）。

已实测加载：`UNet1D(in_ch=5, out_ch=3, base_ch=64)`，112 个 key，1,929,059 参数，`load_state_dict` 通过。注意 `base_ch` 必须是 **64** —— 同目录的 `epoch3.pth`（4.39 MB）是更早一版的架构，`label_mlp.0.weight` 尺寸不匹配，无法载入，不要拿它当参照。

> 该目录的 `log.csv` 与 `final.pth` 时间戳对不上（`final.pth` mtime 5/14，`log.csv` mtime 8/16 且记录至 epoch 30000），且 `final_new.pth` 与 `final.pth` MD5 完全相同（`cb30468d64528fbd192a0f6e6a094e05`）。**功能上不影响** —— 权重能正常加载、也能正常出图 —— 但如果后续要写进论文或对外说明，建议再核对一次 epoch 归属。

**两个容易踩的调用差异**（预计算脚本必须分别处理）：

- `WCcGAN_Generator` / `Baseline_cGAN_Generator`：`generator(noise, bandpass_vec, bandabsorb_vec)`
- `UNet1D_CDDPM`：不走 band 向量，而是先 `make_mask()` 构造 soft mask，再 `DDIMSampler` 迭代；标签需 `/140` 归一化

---

## 4. 数据契约

### 4.1 频段标签

标签是 4 元组 `[pb_start, pb_stop, ab_start, ab_stop]`，单位是**索引**而非 GHz：

```
freq(GHz) = 2.0 + 0.1 * idx         idx ∈ [0, 140]
idx       = round((freq - 2.0) / 0.1)
```

### 4.2 控件与网格

| 控件 | 取值 | 档数 |
|---|---|---|
| 通带中心 | 2.0 – 16.0 GHz，步长 0.2 GHz | 71 |
| 吸收中心 | 2.0 – 16.0 GHz，步长 0.2 GHz | 71 |
| 通带带宽 | {0.4, 0.8, 1.4} GHz | 3 |
| 吸收带宽 | {0.7, 1.4, 2.3} GHz | 3 |
| 模型 | cGAN / CcGAN-Hard / CcGAN-Soft / cDDPM | 4 |

带宽档位取自 `FSR_dataset0603/FSR_band_labels_from_physics_0112.npy` 的分位数（通带 p25/p50/p90，吸收 p25/p50/p75），保证落在模型见得多的区域，生成质量稳定。数据集实测分布：通带 0–2.7 GHz（中位 0.8），吸收 0–5.1 GHz（中位 1.4）。

**切片总数** = 4 模型 × 9 组带宽 = **36**

### 4.3 无效格判定

沿用 `code/plot_heatmap.py` 的规则，满足任一即判为无效：

- 通带与吸收带重叠
- 任一带越出 `[0, 140]` 索引范围

无效格不写入 payload。

### 4.4 切片文件格式 `.bin`

小端序，dense 网格以实现 O(1) 查表：

```
header      magic "FSRS" (4B) | version u16 | gridN u16 = 71
            | model_id u8 | pad u8 | pb_bw f32 | ab_bw f32
index       gridN * gridN * u32      # payload 内字节偏移；0xFFFFFFFF = 无效格
payload     每有效格连续 451B：
              曲线 423B = S11[141] ‖ S21[141] ‖ AR[141]，uint8 量化到 [0,1]
              参数  28B = 7 × float32（已反归一化，原始物理量纲）
```

**查询**：给定 `(i_pb, i_ab)` 两个网格下标 → `offset = index[i_pb * 71 + i_ab]` → 从 `payload_start + offset` 读 451 字节。

**体积**：满格 71×71×(4 + 451) ≈ 2.29 MB/片；按无效格约占一半计，**约 1.2 MB/片，36 片合计约 43 MB**。切换带宽组合时只 fetch 当前那一片，本地服务下无感知。

### 4.5 `manifest.json`

```jsonc
{
  "freq": { "start": 2.0, "step": 0.1, "n": 141 },
  "params": ["d", "diff_r", "gap_sq", "r_sq", "r_sq_sm", "t_sublayer", "w_sq_sm"],
  "param_ranges": {                       // 抄自 param_scaler_v3.pkl 的 data_min_/data_max_
    "d":          [0.2, 0.6],
    "diff_r":     [2.0, 8.4],
    "gap_sq":     [0.1, 0.3],
    "r_sq":       [4.0, 6.0],
    "r_sq_sm":    [0.2, 1.8],
    "t_sublayer": [2.0, 5.0],
    "w_sq_sm":    [0.2, 0.3]
  },
  "model_order":  ["cgan", "ccgan_hard", "ccgan_soft", "cddpm"],
  "model_labels": { "cgan": "cGAN", "ccgan_hard": "CcGAN-Hard",
                    "ccgan_soft": "CcGAN-Soft", "cddpm": "cDDPM" },
  "pb_bw_levels": [0.4, 0.8, 1.4],
  "ab_bw_levels": [0.7, 1.4, 2.3],
  "slices": [
    { "file": "cgan_pb0.4_ab0.7.bin", "model": "cgan", "pb_bw": 0.4, "ab_bw": 0.7 }
  ],
  "recommended": {                        // key 必须等于 slices[].file 的文件名主干
    "cgan_pb0.4_ab0.7": [
      { "pb_center_ghz": 5.4, "ab_center_ghz": 11.2, "score": 0.93 }
    ]
  }
}
```

### 4.6 「效果好的案例」筛选

对每个切片里的每个有效格打分，两个条件都满足才进入候选：

1. **自洽性**：生成曲线 → 逆模型 → 7 参数 → 冻结正模型 `ResNetMLP` → 重建曲线；`score = 1 - normalized_MSE(curve, recon)`
2. **物理合法性**：7 个参数全部落在 Table I 范围内

每档带宽组合取 top-3 写入 `manifest.json` 的 `recommended`，作为左栏「推荐案例」按钮。

> 打分前 7 个参数必须先经 `scaler.inverse_transform` 反归一化再比范围 —— 拿归一化后的值去比 Table I 是错的对齐方式。

---

## 5. 页面版式（版式 C3）

三栏仪表盘，确认后结构图从底部展开。

```
┌──────────────────────────────────────────────────────────────┐
│  标题 · 副标题                                                │
├────────────┬───────────────────────────────┬─────────────────┤
│ 通带中心 ▬ │  ┌─────────────────────────┐  │  物理参数        │
│ 吸收中心 ▬ │  │ S11  ▁▁╲___╱▁▁  (带高亮) │  │  d       0.5788 │
│ ─────────  │  └─────────────────────────┘  │  diff_r  3.5867 │
│ 通带带宽 ▸ │  ┌─────────────────────────┐  │  gap_sq  0.2926 │
│ 吸收带宽 ▸ │  │ S21  ▔▔╱▔▔▔╲▔▔  (带高亮) │  │  r_sq    5.9023 │
│ ─────────  │  └─────────────────────────┘  │  r_sq_sm 0.9596 │
│ 模型     ▾ │  ┌─────────────────────────┐  │  t_sub   4.2768 │
│ ─────────  │  │ AR   ▔▔╲___╱▔▔  (带高亮) │  │  w_sq_sm 0.2706 │
│ 推荐案例   │  └─────────────────────────┘  │ ┌─────────────┐ │
│  ▪ ▪ ▪     │                                │ │ 确认此曲线   │ │
├────────────┴───────────────────────────────┴─└─────────────┘─┤
│              ↓ 点击确认后，此区滑出                              │
│   ┌──────────────────────────────────────────────────────┐   │
│   │           FSR 结构图（figs/3_FSR.png）                 │   │
│   │           参数标注逐个淡入，与右栏数值对应              │   │
│   └──────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────┘
```

### 为什么是 C3

原图 `figs/3_FSR.png` 是 6025×4506，标注极密（r、d、s/2、h₁、h₂、p、w_q、l_s、r_q、gap…）。常驻在 24% 宽的栏里必然糊掉，而做点击放大会让"放大后"那帧脱离主界面，录屏时不好剪。

**确认后展开**同时解决两件事：曲线区在挑选阶段几乎占满全高；点确认后结构图从底部滑出并逐项淡入，给视频一个明确的"揭晓"节拍 —— 这正是这段演示要讲的故事。

**代价（已知并接受）**：结构图在初始画面里不可见，纯静态截图抓不到它。

### 交互细节

- 拖动滑块 → 防抖后从当前切片查表 → 三条曲线交叉淡入（约 150ms）
- 通带/吸收区域在曲线上以半透明色块高亮，位置随滑块实时移动
- 切换模型/带宽 → 若目标切片未缓存则显示轻量加载态，避免录到空白
- 无效格 → 滑块**吸附**到最近有效格，不弹错误

---

## 6. 错误处理

| 情况 | 处理 |
|---|---|
| 切片文件缺失 | 启动时预检 36 个 `.bin` 与 4 个 `.pth`；缺哪个就把哪个模型置灰，并在控制台输出缺的文件名 |
| `manifest.json` 缺失 | 整页显示"请先运行 precompute.py"，不留白屏 |
| 格点为无效 | 滑块吸附，不报错 |
| fetch 失败 | 曲线上覆盖一层可点击重试的提示 |

---

## 7. 测试策略

**预计算脚本**（唯一有真实逻辑的部分，值得写测试）：

- `idx_to_ghz` / `ghz_to_idx` 往返一致性
- 无效格判定：重叠带、越界带各一例
- **切片往返测试**：从 `.bin` 读回的曲线必须与当时生成器直出的曲线逐字节相等
- scaler 一致性：同一曲线经逆模型 + 反归一化，结果与参考值一致

**前端**：不写自动化测试。改为一份手工 checklist，同时充当录屏分镜脚本：

1. 页面加载 → 结构图为隐藏态，曲线区占满
2. 拖通带中心滑块 → 三条曲线跟随更新，高亮区同步移动
3. 切吸收带宽三档 → 曲线形态可见变化
4. 切到 CcGAN-Soft → 曲线重绘
5. 点「推荐案例」→ 跳到已验过的优质样本
6. 点「确认此曲线」→ 结构图滑出，7 个参数标注逐个淡入
7. 切回 cGAN → 结构图收起

---

## 8. 风险

| 风险 | 影响 | 应对 |
|---|---|---|
| **scaler 由 sklearn 1.5.1 序列化，当前环境 1.7.2** | 反归一化可能静默偏移，参数全错但不报错 | 预计算与逆模型推理必须在 pinned 到 1.5.1 的环境里跑；开工前先验证一次往返 |
| cDDPM `final.pth` 的 epoch 归属与文件时间戳不符 | 仅影响对外表述，不影响功能 | 用户已确认它就是 30000 epoch 版本；权重加载正常。若写进论文再核对一次（§3） |
| 生成质量在带宽档位边缘下降 | 某些格子的曲线明显不合理 | §4.6 的打分就是为了把推荐案例锚在优质区；无效/低分格不进入推荐 |
| 43 MB 静态数据进 git | 仓库膨胀 | `demo/data/` 加入 `.gitignore`，只提交 `precompute.py` 与 `manifest.json` 的模板 |

---

## 9. 交付物

```
demo/
  precompute.py         # GPU 离线生成切片
  index.html            # 三栏仪表盘
  app.js                # 查表 + 曲线渲染 + 交互
  style.css
  data/                 # 36 个 .bin + manifest.json（gitignore）
  README.md             # 如何跑 precompute、如何起服务
```

`figs/3_FSR.png` 直接引用，不复制。

---

## 10. 待办（开工前）

**已在本次设计中验证完毕**：

- ✅ 全部 6 个输入资产路径存在且非空（4 个生成器权重 + `figs/3_FSR.png` 2.07 MB + `FSR_band_labels_from_physics_0112.npy`）
- ✅ `v3_inverse_multibranch_resnet_FSR/.../inverse_multibranch_resnet_best_v3.pth` 加载成功，`input_size=423` / `output_size=7`
- ✅ `param_scaler_v3.pkl` 读出 7 个特征的真实范围，与 Table I 吻合

- ✅ cDDPM 权重已确认（`sweep_0513/cDDPM_baseline/model/final.pth`，`UNet1D(base_ch=64)` 加载通过，112 key / 1,929,059 参数）
- ✅ `model/cGAN_baseline/Generator_epoch30000.pth` 载入 `Baseline_cGAN_Generator` 通过（436,984 参数）
- ✅ `v3_forward_resnetmlp_FSR/model/forward_resnetmlp_best_v3.pth` 载入 `ForwardResNetMLP(7→423)` 通过（2,330,535 参数）
- ✅ `.gitignore` 已添加，已忽略 `.superpowers/` 与 `demo/data/`

> 正模型类名是 **`ForwardResNetMLP`**，不是 `ResNetMLP`。构造签名 `ForwardResNetMLP(input_size=7, output_size=423)`，输出 423 维 = S11‖S21‖AR，与逆模型输入同序（`code/utils.py` 的 `curve_all = concatenate((s11, s21, ar))`）。顺序错位不会报错，只会静默给出错误的评分。

**仍需完成**：

1. **固定 sklearn 到 1.5.1** —— 当前环境 1.7.2，加载 `param_scaler_v3.pkl` 已实测触发 `InconsistentVersionWarning`。这是唯一剩余的开工前置项
