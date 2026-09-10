# FSR 演示站 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建一个纯静态展示站：给目标频段标签 → 显示生成模型输出的 S 参数曲线 → 确认后由逆模型给出物理参数并在 FSR 结构图上揭晓。

**Architecture:** GPU 离线预计算 36 个二进制切片（4 模型 × 9 组带宽 × 71×71 网格），运行时用 `python -m http.server` 提供静态文件，浏览器 `fetch()` 拉当前切片并查表渲染。运行时完全不依赖 PyTorch / sklearn。

**Tech Stack:** Python 3.10 / PyTorch 2.9.0+cu128 / NumPy 2.2.6 / pytest 9.1.1（离线）；原生 ES Module + Canvas + Node 24 `node:test`（前端）。

**Spec:** `docs/superpowers/specs/2026-09-10-fsr-demo-site-design.md`

## Global Constraints

- **分支**：所有工作提交在 `demo-site` 分支（已创建，当前分支）。
- **曲线数据约定**：曲线是原始 `[0, 1]` 浮点，**全程不做归一化**。`code/training.py` 里正/逆模型都是直接吃 `dataset["curve_all"]`，没有任何缩放。
- **曲线通道顺序**：一律 **S11 ‖ S21 ‖ AR**（各 141 点，共 423）。来源 `code/utils.py` 的 `curve_all = np.concatenate((s11, s21, ar), axis=1)`。
- **频率索引**：`idx_to_ghz(i) = 2.0 + 0.1 * i`，`i ∈ [0, 140]`，`NUM_FREQ = 141`，`MAX_IDX = 140.0`。
- **参数顺序**：`["d", "diff_r", "gap_sq", "r_sq", "r_sq_sm", "t_sublayer", "w_sq_sm"]`，与 `code/models.py` 的 `PARAM_KEYS` 一致。
- **参数范围（Table I，读自 `param_scaler_v3.pkl`）**：`d` [0.2, 0.6]、`diff_r` [2.0, 8.4]、`gap_sq` [0.1, 0.3]、`r_sq` [4.0, 6.0]、`r_sq_sm` [0.2, 1.8]、`t_sublayer` [2.0, 5.0]、`w_sq_sm` [0.2, 0.3]。
- **模型 id**：`cgan`、`ccgan_hard`、`ccgan_soft`、`cddpm`（小写下划线，出现在文件名、JSON、JS 里）。
- **运行时不得 import sklearn**。scaler 的仿射系数预先抽到 `demo/scaler_v3.json`。原因：pickle 由 sklearn 1.5.1 序列化，当前环境 1.7.2 会触发 `InconsistentVersionWarning`。
- **cDDPM 必须用 `base_ch=64`**。同目录 `epoch3.pth` 是更早架构，`label_mlp.0.weight` 尺寸不符，不可用。
- **正模型类名是 `ForwardResNetMLP`**（不是 `ResNetMLP`），签名 `ForwardResNetMLP(input_size=7, output_size=423)`，输入**已归一化**的参数。
- **网格**：71×71，两个轴的网格下标 `k ∈ [0, 71)` 映射到频率索引 `2 * k`（即 2.0, 2.2, … 16.0 GHz）。
- **带宽档位**：通带 `(0.4, 0.8, 1.4)` GHz，吸收 `(0.7, 1.4, 2.3)` GHz。
- **`.bin` 全部小端序。**
- **本地服务必须从仓库根目录起**：`python -m http.server 8000`，页面地址
  `http://localhost:8000/demo/`。**不能 `cd demo` 再起服务。**
  原因：`index.html` 用 `../figs/3_FSR.png` 引用结构图，而 `http.server` 不会服务
  服务根目录之外的路径 —— 从 `demo/` 起服务时该图必然 404，且只在点「确认」那一刻才暴露。
- **Python 测试与 precompute 则必须 `cd demo` 后运行**（`tests/` 里用平铺 import，
  如 `from labels import ...`，需要 `demo/` 在 `sys.path` 上）。

---

## 文件结构

```
demo/
  extract_scaler.py        # 一次性：把 scaler 仿射系数导出为 JSON
  scaler_v3.json           # 产物，入库
  labels.py                # 索引↔GHz、标签构造、有效性判定
  slice_format.py          # .bin 打包/解包/取格
  models_io.py             # 加载 4 生成器 + 逆 + 正 + scaler；批量出曲线/出参数
  scoring.py               # 案例打分（自洽性 + 物理合法性）
  precompute.py            # CLI 主脚本，产出 data/*.bin + manifest.json
  package.json             # {"type":"module"}，让 node 与浏览器都能用 ESM
  index.html               # 三栏仪表盘
  style.css
  slice.js                 # 浏览器/Node 共用的切片解析与查表
  plot.js                  # Canvas 曲线渲染
  app.js                   # 状态、事件接线、结构图揭晓
  README.md
  tests/
    test_labels.py
    test_slice_format.py
    test_scaler_json.py
    test_models_io.py
    test_scoring.py
    test_roundtrip.py      # Python 写 fixture，并校验往返
    fixtures/              # 由 test_roundtrip.py 生成
    slice.test.js          # Node 交叉校验同一 fixture
  data/                    # 产物，已 gitignore
```

---

## Task 1: 导出 scaler 仿射系数

去掉运行时的 sklearn 依赖 —— `MinMaxScaler(feature_range=(0,1))` 的逆变换就是 `x * scale_ + min_`，把这两个向量抽出来存成 JSON 即可。

**Files:**
- Create: `demo/extract_scaler.py`
- Create: `demo/scaler_v3.json`（由脚本生成）
- Test: `demo/tests/test_scaler_json.py`

**Interfaces:**
- Consumes: 无
- Produces: `demo/scaler_v3.json`，结构为
  `{"suffix": "v3", "params": [7 个名字], "data_min": [7], "data_max": [7], "scale": [7], "min_": [7]}`
  供 Task 3 / Task 5 / Task 6 读取。

- [ ] **Step 1: Write the failing test**

Create `demo/tests/test_scaler_json.py`:

```python
import json
import os
import sys

import numpy as np
import pytest

DEMO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = os.path.dirname(DEMO_DIR)
JSON_PATH = os.path.join(DEMO_DIR, "scaler_v3.json")
PKL_PATH = os.path.join(
    PROJECT_ROOT, "v3_inverse_multibranch_resnet_FSR", "model", "param_scaler_v3.pkl"
)

PARAM_KEYS = ["d", "diff_r", "gap_sq", "r_sq", "r_sq_sm", "t_sublayer", "w_sq_sm"]


@pytest.fixture(scope="module")
def payload():
    with open(JSON_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def test_json_shape(payload):
    for key in ("params", "data_min", "data_max", "scale", "min_"):
        assert len(payload[key]) == 7, key
    assert payload["params"] == PARAM_KEYS


def test_matches_live_sklearn_scaler(payload):
    """JSON 必须与真实 pickle 的 inverse_transform 数值一致。"""
    joblib = pytest.importorskip("joblib")
    scaler = joblib.load(PKL_PATH)

    probe = np.linspace(0.0, 1.0, 7 * 5, dtype=np.float64).reshape(-1, 7)
    expected = scaler.inverse_transform(probe)

    scale = np.asarray(payload["scale"], dtype=np.float64)
    offset = np.asarray(payload["min_"], dtype=np.float64)
    actual = probe * scale + offset

    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd demo && python -m pytest tests/test_scaler_json.py -v`
Expected: FAIL — `FileNotFoundError`（`scaler_v3.json` 尚不存在）。

- [ ] **Step 3: Write minimal implementation**

Create `demo/extract_scaler.py`:

```python
"""One-off: export the MinMaxScaler affine coefficients to JSON.

Runtime code (precompute.py) must NOT import sklearn: the pickle was written by
sklearn 1.5.1 and this environment runs 1.7.2, which triggers
InconsistentVersionWarning. MinMaxScaler(feature_range=(0,1)) inverse_transform
is a plain affine map, so two 7-vectors are all we need.
"""

import json
import os

import joblib

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(DEMO_DIR)

PKL_PATH = os.path.join(
    PROJECT_ROOT, "v3_inverse_multibranch_resnet_FSR", "model", "param_scaler_v3.pkl"
)
OUT_PATH = os.path.join(DEMO_DIR, "scaler_v3.json")

PARAM_KEYS = ["d", "diff_r", "gap_sq", "r_sq", "r_sq_sm", "t_sublayer", "w_sq_sm"]


def main():
    scaler = joblib.load(PKL_PATH)
    data_min = [float(v) for v in scaler.data_min_]
    data_max = [float(v) for v in scaler.data_max_]
    scale = [float(v) for v in scaler.scale_]
    offset = [float(v) for v in scaler.min_]

    payload = {
        "suffix": "v3",
        "source": "v3_inverse_multibranch_resnet_FSR/model/param_scaler_v3.pkl",
        "params": PARAM_KEYS,
        "data_min": data_min,
        "data_max": data_max,
        "scale": scale,
        "min_": offset,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    print(f"wrote {OUT_PATH}")
    for name, lo, hi in zip(PARAM_KEYS, data_min, data_max):
        print(f"  {name:12s} [{lo:.4g}, {hi:.4g}]")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Generate the JSON and run the test**

```bash
cd demo && python extract_scaler.py && python -m pytest tests/test_scaler_json.py -v
```
Expected: 打印 7 行参数范围（`d [0.2, 0.6]` …），然后 2 passed。

- [ ] **Step 5: Commit**

```bash
git add demo/extract_scaler.py demo/scaler_v3.json demo/tests/test_scaler_json.py
git commit -m "feat(demo): export scaler affine coefficients to JSON

移除运行时的 sklearn 依赖：pickle 由 1.5.1 序列化，当前环境 1.7.2
会触发 InconsistentVersionWarning，改为抽出 scale_/min_ 两个向量。"
```

---

## Task 2: 标签与索引换算

**Files:**
- Create: `demo/labels.py`
- Test: `demo/tests/test_labels.py`

**Interfaces:**
- Consumes: 无
- Produces:
  - 常量 `FREQ_START_GHZ=2.0`、`FREQ_STEP_GHZ=0.1`、`NUM_FREQ=141`、`MAX_IDX=140.0`、`GRID_N=71`、`PB_BW_LEVELS_GHZ`、`AB_BW_LEVELS_GHZ`、`PARAM_KEYS`
  - `ghz_to_idx(ghz) -> float` / `idx_to_ghz(idx) -> float`（均接受标量或 ndarray）
  - `grid_k_to_center_idx(k: int) -> int` —— 网格下标 → 频率索引，即 `2 * k`
  - `build_label(pb_center_idx, pb_bw_ghz, ab_center_idx, ab_bw_ghz) -> np.ndarray[4] float32`
  - `is_valid_label(label) -> bool`

- [ ] **Step 1: Write the failing test**

Create `demo/tests/test_labels.py`:

```python
import numpy as np
import pytest

from labels import (
    AB_BW_LEVELS_GHZ,
    GRID_N,
    MAX_IDX,
    NUM_FREQ,
    PB_BW_LEVELS_GHZ,
    build_label,
    ghz_to_idx,
    grid_k_to_center_idx,
    idx_to_ghz,
    is_valid_label,
)


def test_idx_ghz_roundtrip():
    for idx in range(NUM_FREQ):
        assert ghz_to_idx(idx_to_ghz(idx)) == pytest.approx(idx)


def test_idx_to_ghz_endpoints():
    assert idx_to_ghz(0) == pytest.approx(2.0)
    assert idx_to_ghz(140) == pytest.approx(16.0)


def test_grid_k_maps_to_even_index():
    assert [grid_k_to_center_idx(k) for k in range(GRID_N)] == list(range(0, 141, 2))


def test_build_label_symmetric_band():
    label = build_label(70, 0.8, 70, 1.4)
    # 0.8 GHz = 8 index steps -> half-width 4 ; 1.4 GHz -> half-width 7
    np.testing.assert_allclose(label, [66.0, 74.0, 63.0, 77.0])


def test_bandwidth_levels_produce_expected_widths():
    for bw in PB_BW_LEVELS_GHZ:
        label = build_label(70, bw, 70, 1.4)
        assert label[1] - label[0] == pytest.approx(bw / 0.1)
    for bw in AB_BW_LEVELS_GHZ:
        label = build_label(70, 0.8, 70, bw)
        assert label[3] - label[2] == pytest.approx(bw / 0.1)


def test_valid_label_accepts_separated_bands():
    assert is_valid_label(build_label(20, 0.8, 120, 1.4))


def test_rejects_out_of_bounds():
    assert not is_valid_label(np.array([-3.0, 5.0, 100.0, 110.0], dtype=np.float32))
    assert not is_valid_label(np.array([135.0, 143.0, 10.0, 20.0], dtype=np.float32))


def test_rejects_overlapping_bands():
    # passband 60..80, absorption 70..90 -> overlap
    assert not is_valid_label(np.array([60.0, 80.0, 70.0, 90.0], dtype=np.float32))


def test_allows_touching_bands():
    # passband ends exactly where absorption begins
    assert is_valid_label(np.array([60.0, 80.0, 80.0, 100.0], dtype=np.float32))


def test_rejects_inverted_band():
    assert not is_valid_label(np.array([80.0, 60.0, 10.0, 20.0], dtype=np.float32))


def test_max_idx_matches_num_freq():
    assert MAX_IDX == NUM_FREQ - 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd demo && python -m pytest tests/test_labels.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'labels'`。

- [ ] **Step 3: Write minimal implementation**

Create `demo/labels.py`:

```python
"""Frequency-index <-> GHz conversions, band-label construction, and validity.

A band label is the 4-tuple [pb_start, pb_stop, ab_start, ab_stop] in *frequency
index* units, matching the convention the generators and the heatmap scan use:
    freq(GHz) = 2.0 + 0.1 * index,  index in [0, 140]
"""

import numpy as np

FREQ_START_GHZ = 2.0
FREQ_STEP_GHZ = 0.1
NUM_FREQ = 141
MAX_IDX = float(NUM_FREQ - 1)          # 140.0

# Slice grid: band centres sit on a 0.2 GHz lattice -> every other frequency index
GRID_STEP_GHZ = 0.2
GRID_N = 71                            # centres at index 0, 2, ..., 140

PB_BW_LEVELS_GHZ = (0.4, 0.8, 1.4)
AB_BW_LEVELS_GHZ = (0.7, 1.4, 2.3)

PARAM_KEYS = ["d", "diff_r", "gap_sq", "r_sq", "r_sq_sm", "t_sublayer", "w_sq_sm"]


def idx_to_ghz(idx):
    return FREQ_START_GHZ + FREQ_STEP_GHZ * np.asarray(idx, dtype=np.float64)


def ghz_to_idx(ghz):
    return (np.asarray(ghz, dtype=np.float64) - FREQ_START_GHZ) / FREQ_STEP_GHZ


def grid_k_to_center_idx(k):
    """Grid coordinate (0..70) -> frequency index (0, 2, ..., 140)."""
    k = int(k)
    if not 0 <= k < GRID_N:
        raise ValueError(f"grid index {k} out of range [0, {GRID_N})")
    return 2 * k


def build_label(pb_center_idx, pb_bw_ghz, ab_center_idx, ab_bw_ghz):
    """Centres are frequency indices; bandwidths are in GHz. Returns float32[4]."""
    pb_half = float(pb_bw_ghz) / FREQ_STEP_GHZ / 2.0
    ab_half = float(ab_bw_ghz) / FREQ_STEP_GHZ / 2.0
    return np.array(
        [
            float(pb_center_idx) - pb_half,
            float(pb_center_idx) + pb_half,
            float(ab_center_idx) - ab_half,
            float(ab_center_idx) + ab_half,
        ],
        dtype=np.float32,
    )


def is_valid_label(label):
    """False when a band leaves [0, MAX_IDX], is inverted/empty, or overlaps.

    Touching bands (pb_stop == ab_start) are allowed, matching the heatmap scan.
    """
    pb_start, pb_stop, ab_start, ab_stop = (float(v) for v in label)
    if pb_start < 0.0 or pb_stop > MAX_IDX:
        return False
    if ab_start < 0.0 or ab_stop > MAX_IDX:
        return False
    if pb_stop <= pb_start or ab_stop <= ab_start:
        return False
    # half-open overlap test; equality is allowed
    if pb_start < ab_stop and ab_start < pb_stop:
        return False
    return True
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd demo && python -m pytest tests/test_labels.py -v`
Expected: 11 passed。

- [ ] **Step 5: Commit**

```bash
git add demo/labels.py demo/tests/test_labels.py
git commit -m "feat(demo): frequency-index conversions, band labels, validity rules"
```

---

## Task 3: 切片二进制格式

**Files:**
- Create: `demo/slice_format.py`
- Test: `demo/tests/test_slice_format.py`

**Interfaces:**
- Consumes: `labels.GRID_N`
- Produces:
  - 常量 `MAGIC=b"FSRS"`、`VERSION=1`、`HEADER_SIZE=32`、`INDEX_SIZE=20164`、`PAYLOAD_OFFSET=20196`、`INVALID=0xFFFFFFFF`、`CURVE_BYTES=423`、`PARAM_BYTES=28`、`CELL_BYTES=451`
  - `quantize_curve(curve) -> np.uint8[...]` / `dequantize_curve(u8) -> np.float32[...]`
  - `pack_slice(model_id, pb_bw_ghz, ab_bw_ghz, cells) -> bytes`，`cells: dict[(k_pb, k_ab)] -> (uint8[423], float32[7])`
  - `unpack_header(buf) -> dict`
  - `get_cell(buf, k_pb, k_ab) -> (np.uint8[423], np.float32[7]) | None`

- [ ] **Step 1: Write the failing test**

Create `demo/tests/test_slice_format.py`:

```python
import numpy as np
import pytest

from labels import GRID_N
from slice_format import (
    CELL_BYTES,
    CURVE_BYTES,
    HEADER_SIZE,
    INDEX_SIZE,
    INVALID,
    MAGIC,
    PARAM_BYTES,
    PAYLOAD_OFFSET,
    dequantize_curve,
    get_cell,
    pack_slice,
    quantize_curve,
    unpack_header,
)


def _fake_cell(seed):
    rng = np.random.default_rng(seed)
    curve = rng.integers(0, 256, size=CURVE_BYTES, dtype=np.uint8)
    params = rng.uniform(0.0, 8.0, size=7).astype(np.float32)
    return curve, params


def test_constants_are_consistent():
    assert INDEX_SIZE == GRID_N * GRID_N * 4
    assert PAYLOAD_OFFSET == HEADER_SIZE + INDEX_SIZE
    assert CELL_BYTES == CURVE_BYTES + PARAM_BYTES == 451


def test_quantize_roundtrip_within_one_step():
    curve = np.linspace(0.0, 1.0, CURVE_BYTES, dtype=np.float32)
    back = dequantize_curve(quantize_curve(curve))
    assert np.abs(back - curve).max() <= 1.0 / 255 + 1e-6


def test_quantize_clamps_out_of_range():
    got = quantize_curve(np.array([-0.5, 0.0, 0.5, 1.0, 1.5], dtype=np.float32))
    np.testing.assert_array_equal(got, np.array([0, 0, 128, 255, 255], dtype=np.uint8))


def test_header_roundtrip():
    buf = pack_slice(2, 0.8, 1.4, {(0, 0): _fake_cell(1)})
    head = unpack_header(buf)
    assert head["magic"] == MAGIC
    assert head["version"] == 1
    assert head["grid_n"] == GRID_N
    assert head["model_id"] == 2
    assert head["pb_bw_ghz"] == pytest.approx(0.8)
    assert head["ab_bw_ghz"] == pytest.approx(1.4)
    assert head["payload_offset"] == PAYLOAD_OFFSET
    assert head["count"] == 1


def test_get_cell_roundtrip():
    cells = {(3, 7): _fake_cell(1), (60, 12): _fake_cell(2), (70, 70): _fake_cell(3)}
    buf = pack_slice(0, 0.4, 0.7, cells)

    for key, (curve, params) in cells.items():
        got_curve, got_params = get_cell(buf, *key)
        np.testing.assert_array_equal(got_curve, curve)
        np.testing.assert_array_equal(got_params, params)


def test_empty_cells_read_back_as_none():
    buf = pack_slice(0, 0.4, 0.7, {(3, 7): _fake_cell(1)})
    assert get_cell(buf, 0, 0) is None
    assert get_cell(buf, 70, 70) is None


def test_index_is_zero_filled_for_invalid_cells():
    buf = pack_slice(0, 0.4, 0.7, {(3, 7): _fake_cell(1)})
    index = np.frombuffer(buf, dtype="<u4", count=GRID_N * GRID_N, offset=HEADER_SIZE)
    assert (index == INVALID).sum() == GRID_N * GRID_N - 1
    assert index[3 * GRID_N + 7] == 0


def test_declared_size_matches_actual():
    cells = {(i, i): _fake_cell(i) for i in range(5)}
    buf = pack_slice(1, 1.4, 2.3, cells)
    assert len(buf) == PAYLOAD_OFFSET + 5 * CELL_BYTES


def test_bad_magic_rejected():
    buf = bytearray(pack_slice(0, 0.4, 0.7, {}))
    buf[0:4] = b"XXXX"
    with pytest.raises(ValueError, match="magic"):
        unpack_header(bytes(buf))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd demo && python -m pytest tests/test_slice_format.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'slice_format'`。

- [ ] **Step 3: Write minimal implementation**

Create `demo/slice_format.py`:

```python
"""Binary container for one (model, passband-bw, absorption-bw) slice.

Layout (all little-endian):

    offset  size  field
    0       4     magic "FSRS"
    4       2     version u16 (=1)
    6       2     grid_n  u16 (=71)
    8       1     model_id u8
    9       1     pad u8
    10      4     pb_bw_ghz f32
    14      4     ab_bw_ghz f32
    18      4     payload_offset u32
    22      4     count u32 (number of stored cells)
    26      6     reserved zero padding
    32      N*N*4 index    u32 payload offset per cell, 0xFFFFFFFF = invalid
    ...     payload       per valid cell: 423B curve + 28B params

A dense grid is used so a lookup is O(1) with no search.
"""

import struct

import numpy as np

from labels import GRID_N

MAGIC = b"FSRS"
VERSION = 1
HEADER_SIZE = 32
INDEX_SIZE = GRID_N * GRID_N * 4
PAYLOAD_OFFSET = HEADER_SIZE + INDEX_SIZE
INVALID = 0xFFFFFFFF
CURVE_BYTES = 423
PARAM_BYTES = 28
CELL_BYTES = CURVE_BYTES + PARAM_BYTES

_HEADER = struct.Struct("<4sHHBBffII")   # 26 bytes; padded to HEADER_SIZE
assert _HEADER.size <= HEADER_SIZE


def quantize_curve(curve):
    """float in [0,1] -> uint8 in [0,255]."""
    arr = np.asarray(curve, dtype=np.float64)
    return np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)


def dequantize_curve(curve_u8):
    """uint8 in [0,255] -> float32 in [0,1]."""
    return np.asarray(curve_u8, dtype=np.float32) / np.float32(255.0)


def pack_slice(model_id, pb_bw_ghz, ab_bw_ghz, cells):
    """cells: {(k_pb, k_ab): (uint8[423], float32[7])} -> bytes."""
    index = np.full(GRID_N * GRID_N, INVALID, dtype="<u4")
    payload = bytearray()

    for (k_pb, k_ab), (curve, params) in cells.items():
        if not (0 <= k_pb < GRID_N and 0 <= k_ab < GRID_N):
            raise ValueError(f"grid coordinate out of range: ({k_pb}, {k_ab})")
        curve = np.ascontiguousarray(curve, dtype=np.uint8)
        params = np.ascontiguousarray(params, dtype="<f4")
        if curve.shape != (CURVE_BYTES,):
            raise ValueError(f"curve must be ({CURVE_BYTES},), got {curve.shape}")
        if params.shape != (7,):
            raise ValueError(f"params must be (7,), got {params.shape}")

        index[k_pb * GRID_N + k_ab] = len(payload)
        payload += curve.tobytes()
        payload += params.tobytes()

    header = _HEADER.pack(
        MAGIC, VERSION, GRID_N, int(model_id), 0,
        float(pb_bw_ghz), float(ab_bw_ghz), PAYLOAD_OFFSET, len(cells),
    )
    header += b"\x00" * (HEADER_SIZE - len(header))
    return header + index.tobytes() + bytes(payload)


def unpack_header(buf):
    if len(buf) < HEADER_SIZE:
        raise ValueError(f"buffer too short for header: {len(buf)} bytes")
    magic, version, grid_n, model_id, _pad, pb_bw, ab_bw, payload_off, count = \
        _HEADER.unpack_from(buf, 0)

    if magic != MAGIC:
        raise ValueError(f"bad magic: {magic!r}, expected {MAGIC!r}")
    if version != VERSION:
        raise ValueError(f"unsupported version {version}, expected {VERSION}")
    if grid_n != GRID_N:
        raise ValueError(f"grid_n {grid_n}, expected {GRID_N}")
    if payload_off != PAYLOAD_OFFSET:
        raise ValueError(f"payload_offset {payload_off}, expected {PAYLOAD_OFFSET}")

    return {
        "magic": magic,
        "version": version,
        "grid_n": grid_n,
        "model_id": model_id,
        "pb_bw_ghz": pb_bw,
        "ab_bw_ghz": ab_bw,
        "payload_offset": payload_off,
        "count": count,
    }


def get_cell(buf, k_pb, k_ab):
    """Return (curve_uint8[423], params_float32[7]) or None when the cell is empty."""
    offset = int(
        np.frombuffer(
            buf, dtype="<u4", count=1, offset=HEADER_SIZE + (k_pb * GRID_N + k_ab) * 4
        )[0]
    )
    if offset == INVALID:
        return None

    base = PAYLOAD_OFFSET + offset
    curve = np.frombuffer(buf, dtype=np.uint8, count=CURVE_BYTES, offset=base)
    params = np.frombuffer(buf, dtype="<f4", count=7, offset=base + CURVE_BYTES)
    return curve, params
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd demo && python -m pytest tests/test_slice_format.py -v`
Expected: 9 passed。

- [ ] **Step 5: Commit**

```bash
git add demo/slice_format.py demo/tests/test_slice_format.py
git commit -m "feat(demo): binary slice format (pack, unpack, O(1) cell lookup)"
```

---

## Task 4: 模型加载与曲线/参数生成

这是本计划里最容易出错的一环。三个陷阱：cGAN 只吐 282 维（无 S11），cDDPM 需要 `*0.5+0.5` 反归一化，正模型吃的是**归一化后**的参数。

**Files:**
- Create: `demo/models_io.py`
- Test: `demo/tests/test_models_io.py`

**Interfaces:**
- Consumes: `labels.PARAM_KEYS`、`labels.MAX_IDX`、`scaler_v3.json`
- Produces:
  - 常量 `MODEL_IDS = ["cgan", "ccgan_hard", "ccgan_soft", "cddpm"]`、`CURVE_DIM=423`、`NOISE_DIM=56`
  - `class Engine`，字段 `device`、`generators: dict[str, nn.Module]`、`sampler`（cDDPM 的 `DDIMSampler` 或 `None`）、`inverse`、`forward`、`scale: np.ndarray[7]`、`offset: np.ndarray[7]`
  - `load_engine(model_ids=None, device=None) -> Engine`
  - `generate_curves(engine, model_id, labels, fixed_noise=None, seed=None) -> np.float32[N,3,141]`
  - `generate_curve(engine, model_id, label, fixed_noise=None, seed=None) -> np.float32[3,141]`（单条便捷包装）
  - `predict_params(engine, curves) -> np.float32[N,7]`（**返回秩恒为 2**，单条曲线也返回 `(1,7)`），`curves` 为 `(N,423)`、`(N,3,141)`，或单条的 `(423,)` / `(3,141)`

- [ ] **Step 1: Write the failing test**

Create `demo/tests/test_models_io.py`:

```python
import numpy as np
import pytest
import torch

from labels import MAX_IDX, build_label
from models_io import (
    CURVE_DIM,
    MODEL_IDS,
    generate_curve,
    generate_curves,
    load_engine,
    predict_params,
)


@pytest.fixture(scope="module")
def engine():
    return load_engine()


def test_all_four_models_load(engine):
    assert set(engine.generators) == {"cgan", "ccgan_hard", "ccgan_soft"}
    assert engine.sampler is not None          # cDDPM
    assert engine.inverse is not None
    assert engine.forward is not None


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_curve_shape_and_range(engine, model_id):
    label = build_label(20, 0.8, 120, 1.4)
    curve = generate_curve(engine, model_id, label)

    assert curve.shape == (3, 141)
    assert curve.dtype == np.float32
    assert np.isfinite(curve).all()
    assert curve.min() >= -1e-6, f"{model_id} min {curve.min()}"
    assert curve.max() <= 1.0 + 1e-6, f"{model_id} max {curve.max()}"


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_params_shape_and_finite(engine, model_id):
    label = build_label(20, 0.8, 120, 1.4)
    curve = generate_curve(engine, model_id, label)
    params = predict_params(engine, curve.reshape(-1))

    assert params.shape == (1, 7)
    assert np.isfinite(params).all()


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_gan_models_are_deterministic_given_fixed_noise(engine, model_id):
    if model_id == "cddpm":
        pytest.skip("cDDPM determinism is covered by the seed test below")
    label = build_label(30, 0.4, 100, 2.3)
    a = generate_curve(engine, model_id, label, fixed_noise=engine.fixed_noise)
    b = generate_curve(engine, model_id, label, fixed_noise=engine.fixed_noise)
    np.testing.assert_array_equal(a, b)


def test_cddpm_is_reproducible_under_a_fixed_seed(engine):
    label = build_label(30, 0.4, 100, 2.3)
    a = generate_curve(engine, "cddpm", label, seed=1234)
    b = generate_curve(engine, "cddpm", label, seed=1234)
    np.testing.assert_array_equal(a, b)


def test_batched_matches_single(engine):
    labels = np.stack(
        [
            build_label(10, 0.8, 100, 1.4),
            build_label(30, 0.8, 120, 1.4),
        ]
    )
    batched = generate_curves(engine, "ccgan_hard", labels, fixed_noise=engine.fixed_noise)
    for i, label in enumerate(labels):
        single = generate_curve(engine, "ccgan_hard", label, fixed_noise=engine.fixed_noise)
        np.testing.assert_allclose(batched[i], single, rtol=0, atol=1e-5)


def test_predict_params_accepts_flat_and_channeled(engine):
    label = build_label(20, 0.8, 120, 1.4)
    curve = generate_curve(engine, "ccgan_soft", label)
    flat = predict_params(engine, curve.reshape(-1))
    chan = predict_params(engine, curve)
    np.testing.assert_allclose(flat, chan, rtol=0, atol=1e-6)


def test_retrieved_params_land_inside_table_i(engine):
    """A well-supported label should retrieve in-range physical parameters."""
    label = build_label(20, 0.8, 120, 1.4)
    curve = generate_curve(engine, "ccgan_soft", label)
    params = predict_params(engine, curve.reshape(-1))

    lo = np.asarray(engine.data_min)
    hi = np.asarray(engine.data_max)
    assert (params >= lo - 1e-3).all(), params
    assert (params <= hi + 1e-3).all(), params


def test_curve_dim_matches_423():
    assert CURVE_DIM == 3 * 141
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd demo && python -m pytest tests/test_models_io.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'models_io'`。

- [ ] **Step 3: Write minimal implementation**

Create `demo/models_io.py`:

```python
"""Load the four generators plus the inverse/forward networks, and run them.

Three things this module exists to get right:

1. ``Baseline_cGAN_Generator`` emits a *flat 282-vector* (S21 then AR) and never
   produces S11. ``WCcGAN_Generator`` emits ``(3, 141)`` = S11, S21, AR.
2. cDDPM samples in [-1, 1]; everything else is already in [0, 1].
3. ``ForwardResNetMLP`` takes *scaled* parameters and returns the 423-d curve.
"""

import json
import os
import sys

import numpy as np
import torch

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(DEMO_DIR)
CODE_DIR = os.path.join(PROJECT_ROOT, "code")

if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

import plot_heatmap as ph  # noqa: E402  (defines the generator classes)

from labels import MAX_IDX, PARAM_KEYS  # noqa: E402

MODEL_IDS = ["cgan", "ccgan_hard", "ccgan_soft", "cddpm"]
CURVE_DIM = 423
NOISE_DIM = 14 * 4
DDIM_STEPS = 20

_MODEL_SPECS = {
    "cgan": {
        "cls": "Baseline_cGAN_Generator",
        "weights": "model/cGAN_baseline/Generator_epoch30000.pth",
    },
    "ccgan_hard": {
        "cls": "WCcGAN_Generator",
        "weights": "sweep_0307/CcGAN_hard/model/Generator_epoch10000.pth",
    },
    "ccgan_soft": {
        "cls": "WCcGAN_Generator",
        "weights": "sweep_0307/CcGAN_soft/model/Generator_epoch10000.pth",
    },
}
_CDDPM_WEIGHTS = "sweep_0513/cDDPM_baseline/model/final.pth"
_CDDPM_BASE_CH = 64
_INVERSE_PATH = (
    "v3_inverse_multibranch_resnet_FSR/model/inverse_multibranch_resnet_best_v3.pth"
)
_FORWARD_PATH = "v3_forward_resnetmlp_FSR/model/forward_resnetmlp_best_v3.pth"
_SCALER_JSON = os.path.join(DEMO_DIR, "scaler_v3.json")


class Engine:
    """Holds every loaded network plus the scaler coefficients."""

    def __init__(self, device, generators, sampler, inverse, forward, scaler):
        self.device = device
        self.generators = generators
        self.sampler = sampler
        self.inverse = inverse
        self.forward = forward
        self.scale = np.asarray(scaler["scale"], dtype=np.float32)
        self.offset = np.asarray(scaler["min_"], dtype=np.float32)
        self.data_min = np.asarray(scaler["data_min"], dtype=np.float32)
        self.data_max = np.asarray(scaler["data_max"], dtype=np.float32)
        self.params = list(scaler["params"])
        # One noise vector shared by every GAN cell, mirroring plot_heatmap.py
        gen = torch.Generator(device="cpu").manual_seed(20260910)
        self.fixed_noise = torch.randn(1, NOISE_DIM, generator=gen).to(device)


def _require(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"missing model asset: {path}")
    return path


def load_engine(model_ids=None, device=None):
    model_ids = list(model_ids) if model_ids else list(MODEL_IDS)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    with open(_SCALER_JSON, "r", encoding="utf-8") as fh:
        scaler = json.load(fh)
    if list(scaler["params"]) != PARAM_KEYS:
        raise ValueError(f"scaler params {scaler['params']} != {PARAM_KEYS}")

    generators = {}
    for model_id in model_ids:
        if model_id == "cddpm":
            continue
        spec = _MODEL_SPECS[model_id]
        net = getattr(ph, spec["cls"])().to(device)
        weights = _require(os.path.join(PROJECT_ROOT, spec["weights"]))
        net.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
        net.eval()
        generators[model_id] = net

    sampler = None
    if "cddpm" in model_ids:
        cddpm = ph.UNet1D_CDDPM(in_ch=5, out_ch=3, base_ch=_CDDPM_BASE_CH).to(device)
        weights = _require(os.path.join(PROJECT_ROOT, _CDDPM_WEIGHTS))
        ckpt = torch.load(weights, map_location=device, weights_only=True)
        cddpm.load_state_dict(ckpt if "model" not in ckpt else ckpt["model"])
        cddpm.eval()
        sampler = ph.DDIMSampler(cddpm, device=device)

    # The inverse/forward classes live in code/models.py, not plot_heatmap.py.
    # Note the class name: ForwardResNetMLP, *not* ResNetMLP.
    import models as models_mod

    inverse = models_mod.InverseMultiBranchResNet(
        input_size=CURVE_DIM, output_size=len(PARAM_KEYS)
    ).to(device)
    inverse.load_state_dict(
        torch.load(_require(os.path.join(PROJECT_ROOT, _INVERSE_PATH)),
                   map_location=device, weights_only=True)
    )
    inverse.eval()

    forward = models_mod.ForwardResNetMLP(
        input_size=len(PARAM_KEYS), output_size=CURVE_DIM
    ).to(device)
    forward.load_state_dict(
        torch.load(_require(os.path.join(PROJECT_ROOT, _FORWARD_PATH)),
                   map_location=device, weights_only=True)
    )
    forward.eval()

    return Engine(device, generators, sampler, inverse, forward, scaler)


@torch.no_grad()
def generate_curves(engine, model_id, labels, fixed_noise=None, seed=None):
    """labels: (N, 4) float32 in frequency-index units -> float32 (N, 3, 141)."""
    labels = np.atleast_2d(np.asarray(labels, dtype=np.float32))
    lab = torch.tensor(labels, dtype=torch.float32, device=engine.device)
    ybp, yab = lab[:, 0:2], lab[:, 2:4]
    n = labels.shape[0]

    if model_id == "cddpm":
        if seed is not None:
            torch.manual_seed(seed)
        shape = (n, 3, ph.FREQ_LEN)
        masks = torch.stack(
            [
                ph.make_mask_cddpm(ybp[:, 0:1], ybp[:, 1:2]),
                ph.make_mask_cddpm(yab[:, 0:1], yab[:, 1:2]),
            ],
            dim=1,
        )
        y_norm = lab / MAX_IDX
        out = engine.sampler.sample(
            shape, masks, y_norm, engine.device, ddim_steps=DDIM_STEPS
        )
        # DDIM works in [-1, 1]; map back to the [0, 1] convention
        return (out * 0.5 + 0.5).clamp(0, 1).cpu().numpy().astype(np.float32)

    net = engine.generators[model_id]
    noise = fixed_noise if fixed_noise is not None else engine.fixed_noise
    noise = noise.expand(n, -1)
    out = net(noise, ybp, yab).cpu().numpy()

    if model_id == "cgan":
        # Flat (N, 282): channel 0 = S21, channel 1 = AR. No S11 head, so recover
        # it from the energy identity the CcGAN generator bakes in:
        #     s11 = sqrt(1 - s21^2 - ar)
        flat = out.reshape(n, 2, ph.FREQ_LEN)
        s21, ar = flat[:, 0, :], flat[:, 1, :]
        s11 = np.sqrt(np.clip(1.0 - s21**2 - ar, 0.0, 1.0) + 1e-8)
    else:
        # (N, 3, 141) = S11, S21, AR
        s11, s21, ar = out[:, 0, :], out[:, 1, :], out[:, 2, :]

    return np.stack([s11, s21, ar], axis=1).astype(np.float32)


def generate_curve(engine, model_id, label, fixed_noise=None, seed=None):
    return generate_curves(engine, model_id, np.asarray(label)[None, :],
                           fixed_noise=fixed_noise, seed=seed)[0]


@torch.no_grad()
def predict_params(engine, curves):
    """curves: (N,423) | (N,3,141) | (423,) | (3,141), float in [0,1] -> float32 (N,7).

    The batch axis may be dropped for a single curve, in either representation.
    Return rank is ALWAYS 2 — (1,7) for a single curve, never (7,). A rank that
    varies with N makes params[0] silently return a scalar instead of a 7-vector.
    """
    arr = np.asarray(curves, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]                                   # single flat curve
    elif arr.ndim == 3:
        arr = arr.reshape(arr.shape[0], -1)                  # (N, 3, 141)
    elif arr.ndim == 2 and arr.shape == (3, ph.FREQ_LEN):
        arr = arr.reshape(1, -1)                             # single channeled curve
    if arr.shape[1] != CURVE_DIM:
        raise ValueError(f"expected {CURVE_DIM} curve values, got {arr.shape[1]}")

    x = torch.tensor(arr, dtype=torch.float32, device=engine.device)
    scaled = engine.inverse(x).cpu().numpy()
    return (scaled * engine.scale + engine.offset).astype(np.float32)


@torch.no_grad()
def forward_curves(engine, params):
    """params: (N, 7) *physical* values -> float32 (N, 423) predicted curve."""
    arr = np.atleast_2d(np.asarray(params, dtype=np.float32))
    scaled = (arr - engine.offset) / engine.scale          # inverse of predict_params
    x = torch.tensor(scaled, dtype=torch.float32, device=engine.device)
    return engine.forward(x).cpu().numpy().astype(np.float32)
```

> **注意** `forward_curves` 里 `(arr - offset) / scale` 是 `arr = scaled * scale + offset` 的逆 —— 正模型吃的是**归一化后**的参数，这一步写错不会报错，只会静默给出错误的评分。Task 6 有一条专门验证它的测试。

- [ ] **Step 4: Run test to verify it passes**

Run: `cd demo && python -m pytest tests/test_models_io.py -v`
Expected: 全部 passed（约 14 项；首次运行需加载 4 个模型，约 10–30 秒）。

- [ ] **Step 5: Commit**

```bash
git add demo/models_io.py demo/tests/test_models_io.py
git commit -m "feat(demo): unified model engine (4 generators + inverse + forward)

处理三个静默陷阱：cGAN 只吐 282 维需用能量守恒补 S11；cDDPM 在
[-1,1] 空间需 *0.5+0.5；正模型吃归一化参数。"
```

---

## Task 5: 案例打分

**Files:**
- Create: `demo/scoring.py`
- Test: `demo/tests/test_scoring.py`

**Interfaces:**
- Consumes: `models_io.Engine`、`models_io.forward_curves`、`models_io.predict_params`
- Produces:
  - `params_in_range(engine, params) -> bool`（7 个参数全在 Table I 内，容差 1e-3）
  - `self_consistency(engine, curves) -> np.float32[N]`，`1 - RMSE(生成曲线, 正模型重建曲线)`，裁剪到 `[0, 1]`
  - `score_cells(engine, curves, params) -> dict`，含 `params_ok: bool`、`self_consistency: float`、`score: float`（`params_ok` 为真时取自洽性，否则 0）

- [ ] **Step 1: Write the failing test**

Create `demo/tests/test_scoring.py`:

```python
import numpy as np
import pytest

from labels import build_label
from models_io import generate_curve, load_engine, predict_params
from scoring import params_in_range, score_cells, self_consistency


@pytest.fixture(scope="module")
def engine():
    return load_engine()


@pytest.fixture(scope="module")
def sample(engine):
    label = build_label(20, 0.8, 120, 1.4)
    curve = generate_curve(engine, "ccgan_soft", label)
    params = predict_params(engine, curve.reshape(-1))
    return curve, params


def test_params_in_range_accepts_retrieved(engine, sample):
    """A curve the generator actually produced should retrieve in-range params."""
    _, params = sample
    assert params_in_range(engine, params)


def test_params_in_range_rejects_out_of_range(engine):
    bad = np.array([[0.05, 3.0, 0.2, 5.0, 1.0, 3.0, 0.25]], dtype=np.float32)  # d too small
    assert not params_in_range(engine, bad)

    good = np.array([[0.4, 3.0, 0.2, 5.0, 1.0, 3.0, 0.25]], dtype=np.float32)
    assert params_in_range(engine, good)


def test_self_consistency_is_bounded(engine, sample):
    curve, _ = sample
    score = self_consistency(engine, np.stack([curve]))
    assert score.shape == (1,)
    assert 0.0 <= score[0] <= 1.0


def test_self_consistency_penalises_a_mismatched_curve(engine, sample):
    curve, _ = sample
    good = self_consistency(engine, np.stack([curve]))[0]

    inverted = np.stack([1.0 - curve])           # deliberately wrong curve
    bad = self_consistency(engine, inverted)[0]
    assert bad < good


def test_score_cells_shape_and_bounds(engine, sample):
    curve, params = sample
    out = score_cells(engine, np.stack([curve]), params)

    assert out["params_ok"].shape == (1,)
    assert out["score"].shape == (1,)
    assert 0.0 <= out["score"][0] <= 1.0


def test_score_is_zero_when_params_out_of_range(engine, sample):
    curve, _ = sample
    bad = np.array([[9.9, 3.0, 0.2, 5.0, 1.0, 3.0, 0.25]], dtype=np.float32)
    out = score_cells(engine, np.stack([curve]), bad)
    assert not out["params_ok"][0]
    assert out["score"][0] == pytest.approx(0.0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd demo && python -m pytest tests/test_scoring.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'scoring'`。

- [ ] **Step 3: Write minimal implementation**

Create `demo/scoring.py`:

```python
"""Score a generated cell for the "recommended cases" list.

Two independent gates, both must pass:

* **Physical validity** - all seven retrieved parameters inside their Table I
  range. This is a hard gate: an out-of-range retrieval scores zero.
* **Self-consistency** - push the retrieved parameters back through the frozen
  forward network and compare with the generated curve. A low RMSE means the
  generator and the inverse agree, which is what makes a case good to show.
"""

import numpy as np

from models_io import forward_curves, predict_params

RANGE_TOL = 1e-3


def params_in_range(engine, params):
    """True when every parameter sits inside its Table I range."""
    arr = np.atleast_2d(np.asarray(params, dtype=np.float32))
    return bool(
        ((arr >= engine.data_min - RANGE_TOL) & (arr <= engine.data_max + RANGE_TOL)).all()
    )


def self_consistency(engine, curves):
    """1 - RMSE(generated curve, forward reconstruction). 1.0 is a perfect match."""
    arr = np.asarray(curves, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    flat = arr.reshape(arr.shape[0], -1)

    params = predict_params(engine, flat)
    recon = forward_curves(engine, params)

    rmse = np.sqrt(np.mean((recon - flat) ** 2, axis=1))
    return np.clip(1.0 - rmse, 0.0, 1.0).astype(np.float32)


def score_cells(engine, curves, params):
    """Per-cell score used to build the recommended list."""
    arr = np.atleast_2d(np.asarray(curves, dtype=np.float32))
    flat = arr.reshape(arr.shape[0], -1)

    ok = np.array([params_in_range(engine, p) for p in np.atleast_2d(params)])
    consistency = self_consistency(engine, flat)

    return {
        "params_ok": ok,
        "self_consistency": consistency,
        "score": np.where(ok, consistency, 0.0).astype(np.float32),
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd demo && python -m pytest tests/test_scoring.py -v`
Expected: 6 passed。

- [ ] **Step 5: Commit**

```bash
git add demo/scoring.py demo/tests/test_scoring.py
git commit -m "feat(demo): case scoring (physical range gate + forward self-consistency)"
```

---

## Task 6: 预计算主脚本

**Files:**
- Create: `demo/precompute.py`
- Test: `demo/tests/test_roundtrip.py`

**Interfaces:**
- Consumes: `labels.*`、`slice_format.*`、`models_io.*`、`scoring.*`
- Produces:
  - `slice_filename(model_id, pb_bw, ab_bw) -> str`，形如 `cgan_pb0.4_ab0.7.bin`
  - `build_slice(engine, model_id, pb_bw, ab_bw, grid_n=GRID_N, chunk=256) -> (bytes, dict)`
    返回 `.bin` 字节与 `{"scores": {(k_pb,k_ab): float}, "recommended": [...]}`
  - CLI：`python precompute.py [--out-dir data] [--models cgan,ccgan_hard] [--limit 12] [--dry-run]`

- [ ] **Step 1: Write the failing test**

Create `demo/tests/test_roundtrip.py`:

```python
import json
import os

import numpy as np
import pytest

from labels import GRID_N, build_label, grid_k_to_center_idx
from models_io import generate_curves, load_engine
from precompute import build_slice, slice_filename
from slice_format import CELL_BYTES, PAYLOAD_OFFSET, dequantize_curve, get_cell, unpack_header

FIXTURE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
SMALL_GRID = 8


@pytest.fixture(scope="module")
def engine():
    return load_engine(["cgan"])


@pytest.fixture(scope="module")
def small_slice(engine):
    # Bandwidths are the NARROWEST pair on purpose. A small grid only spans band
    # centres 2.0 .. 2.0+0.2*(grid_n-1) GHz, and two bands are disjoint only when
    # their centres are >= (pb_bw + ab_bw) / 0.2 grid steps apart. At 8x8 the
    # 0.8/1.4 pair admits ZERO valid cells (verified); 0.4/0.7 admits 16 of 64.
    blob, meta = build_slice(engine, "cgan", 0.4, 0.7, grid_n=SMALL_GRID)
    return blob, meta


def test_slice_filename_format():
    assert slice_filename("ccgan_hard", 1.4, 0.7) == "ccgan_hard_pb1.4_ab0.7.bin"


def test_slice_header(small_slice):
    blob, _ = small_slice
    head = unpack_header(blob)
    assert head["pb_bw_ghz"] == pytest.approx(0.4)
    assert head["ab_bw_ghz"] == pytest.approx(0.7)


def test_only_valid_cells_are_stored(small_slice):
    blob, _ = small_slice
    head = unpack_header(blob)
    # Bound against SMALL_GRID, not GRID_N: the slice only covers an 8x8 sub-grid,
    # so `count < 71*71` would hold even if every one of the 64 cells were stored
    # and the "sparse" claim this test exists to make would go untested.
    assert 0 < head["count"] < SMALL_GRID * SMALL_GRID  # sparse: some cells are invalid


def test_cells_outside_the_small_grid_are_invalid(small_slice):
    blob, _ = small_slice
    assert get_cell(blob, GRID_N - 1, GRID_N - 1) is None


def test_size_matches_declared_count(small_slice):
    blob, _ = small_slice
    head = unpack_header(blob)
    assert len(blob) == PAYLOAD_OFFSET + head["count"] * CELL_BYTES


def test_stored_curve_matches_generator_within_quantisation(engine, small_slice):
    """The whole point of the slice: what the browser draws is what the model made."""
    blob, _ = small_slice

    stored = {}
    for k_pb in range(SMALL_GRID):
        for k_ab in range(SMALL_GRID):
            cell = get_cell(blob, k_pb, k_ab)
            if cell is not None:
                stored[(k_pb, k_ab)] = cell

    assert stored, "expected at least one valid cell"
    # Regenerate ALL stored cells, not a subset: on CUDA the ConvTranspose stack
    # selects its cuDNN algorithm per batch size, so a different batch yields curves
    # shifted by ~0.007 — far beyond the 1/255 quantisation tolerance. Matching
    # build_slice's chunk batch size makes fresh[i] bit-identical to the stored source.
    keys = list(stored)

    labels = np.stack(
        [
            build_label(grid_k_to_center_idx(k_pb), 0.4, grid_k_to_center_idx(k_ab), 0.7)
            for k_pb, k_ab in keys
        ]
    )
    fresh = generate_curves(engine, "cgan", labels, fixed_noise=engine.fixed_noise)

    for i, key in enumerate(keys):
        curve_u8, _ = stored[key]
        decoded = dequantize_curve(curve_u8).reshape(3, 141)
        assert np.abs(decoded - fresh[i]).max() <= 1.0 / 255 + 1e-5, key


def test_recommended_entries_reference_stored_cells(small_slice):
    blob, meta = small_slice
    assert isinstance(meta["recommended"], list)
    for entry in meta["recommended"]:
        k_pb, k_ab = entry["k_pb"], entry["k_ab"]
        assert get_cell(blob, k_pb, k_ab) is not None
        assert 0.0 <= entry["score"] <= 1.0

    # Rank order feeds the demo's "recommended" buttons, so it is part of the
    # contract rather than incidental. (Ruling R13 governs how they are *presented*;
    # the ordering itself still has to be sorted.)
    scores = [e["score"] for e in meta["recommended"]]
    assert scores == sorted(scores, reverse=True), scores


def test_writes_fixture_for_the_node_test(small_slice):
    """Emit a tiny .bin plus expected values for the cross-language test."""
    blob, _ = small_slice

    expected = {}
    for k_pb in range(SMALL_GRID):
        for k_ab in range(SMALL_GRID):
            cell = get_cell(blob, k_pb, k_ab)
            if cell is None:
                expected[f"{k_pb},{k_ab}"] = None
                continue
            curve_u8, params = cell
            expected[f"{k_pb},{k_ab}"] = {
                "curve_sha": _sha(curve_u8.tobytes()),
                "first3": [int(v) for v in curve_u8[:3]],
                "params": [float(v) for v in params],
            }

    bin_path = os.path.join(FIXTURE_DIR, "tiny.bin")
    json_path = os.path.join(FIXTURE_DIR, "tiny_expected.json")
    payload = {"grid_n": GRID_N, "small_grid": SMALL_GRID, "cells": expected}

    # The fixture is TRACKED, and generate_curves is not bit-stable across devices
    # or torch versions (cuDNN picks its ConvTranspose algorithm per device). Writing
    # unconditionally would silently rewrite the committed golden bytes on any machine
    # that differs from the canonical CUDA one, leaving a dirty tree and quietly
    # changing what Task 8 verifies.
    #
    # Per-file, not pair-wise. An `exists(a) and exists(b)` gate writes BOTH files
    # whenever either is missing, so deleting just one of them silently overwrites
    # the surviving tracked file - the exact failure this guard exists to prevent.
    # Compare whatever is present; bootstrap whatever is absent. Nothing that
    # already exists is ever written.
    stale = []
    if os.path.exists(bin_path):
        with open(bin_path, "rb") as fh:
            if fh.read() != blob:
                stale.append(bin_path)
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as fh:
            if json.load(fh) != payload:
                stale.append(json_path)
    if stale:
        pytest.fail(
            "fixture(s) no longer match what this run produces:\n"
            + "\n".join(f"    {p}" for p in stale)
            + "\nThat is expected when the device, torch version, or cuDNN algorithm\n"
            "selection changes - generate_curves is not bit-stable across them.\n"
            "The fixture is committed so Task 8's Node test runs on a fresh clone,\n"
            "so regenerating it must be deliberate: delete the file(s) named above\n"
            "and re-run this test, then commit the result."
        )

    os.makedirs(FIXTURE_DIR, exist_ok=True)
    if not os.path.exists(bin_path):
        with open(bin_path, "wb") as fh:
            fh.write(blob)
    if not os.path.exists(json_path):
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

    # A step that only writes files can never fail, which makes it useless as a
    # test. Assert the fixture is one the Node cross-language test can actually use.
    assert os.path.getsize(bin_path) == len(blob), "tiny.bin truncated on write"
    assert os.path.getsize(json_path) > 0, "tiny_expected.json is empty"
    assert any(v is not None for v in expected.values()), "fixture carries no valid cells"


def _sha(data):
    import hashlib

    return hashlib.sha256(data).hexdigest()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd demo && python -m pytest tests/test_roundtrip.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'precompute'`。

- [ ] **Step 3: Write minimal implementation**

Create `demo/precompute.py`:

```python
"""Offline: turn the generators into static slices the browser can fetch.

Run this on the GPU box, then serve demo/ with `python -m http.server`.

    python precompute.py                 # full run, all four models
    python precompute.py --limit 12      # tiny smoke run
    python precompute.py --models cgan   # one model
"""

import argparse
import json
import os
import time

import numpy as np

from labels import (
    AB_BW_LEVELS_GHZ,
    GRID_N,
    PB_BW_LEVELS_GHZ,
    PARAM_KEYS,
    build_label,
    grid_k_to_center_idx,
    is_valid_label,
)
from models_io import MODEL_IDS, generate_curves, load_engine, predict_params
from scoring import score_cells
from slice_format import (
    CELL_BYTES,
    PAYLOAD_OFFSET,
    dequantize_curve,
    pack_slice,
    quantize_curve,
    unpack_header,
)

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT_DIR = os.path.join(DEMO_DIR, "data")
RECOMMENDED_PER_SLICE = 3
DEFAULT_CHUNK = 256

# Display names live here rather than inline in build_manifest so there is one
# source of truth: the assert fails at import if a model id is ever added to
# MODEL_IDS without a label, instead of the frontend silently rendering ""
# and the UI falling back to the raw id.
MODEL_LABELS = {
    "cgan": "cGAN",
    "ccgan_hard": "CcGAN-Hard",
    "ccgan_soft": "CcGAN-Soft",
    "cddpm": "cDDPM",
}
assert set(MODEL_LABELS) == set(MODEL_IDS), "MODEL_LABELS must cover every MODEL_IDS entry"


def slice_filename(model_id, pb_bw, ab_bw):
    return f"{model_id}_pb{pb_bw:.1f}_ab{ab_bw:.1f}.bin"


def build_slice(engine, model_id, pb_bw, ab_bw, grid_n=GRID_N, chunk=DEFAULT_CHUNK):
    """Returns (slice_bytes, meta) where meta carries per-cell scores."""
    coords, labels = [], []
    for k_pb in range(grid_n):
        for k_ab in range(grid_n):
            label = build_label(
                grid_k_to_center_idx(k_pb), pb_bw, grid_k_to_center_idx(k_ab), ab_bw
            )
            if is_valid_label(label):
                coords.append((k_pb, k_ab))
                labels.append(label)

    if not coords:
        return pack_slice(MODEL_IDS.index(model_id), pb_bw, ab_bw, {}), {
            "scores": {},
            "recommended": [],
        }

    labels = np.stack(labels)
    cells, scores = {}, {}

    for start in range(0, len(coords), chunk):
        chunk_labels = labels[start:start + chunk]
        chunk_coords = coords[start:start + chunk]

        raw = generate_curves(
            engine, model_id, chunk_labels, fixed_noise=engine.fixed_noise,
            seed=20260910 + start,
        )
        quant = np.stack([quantize_curve(c) for c in raw])          # (N, 3, 141)
        dequant = np.stack(
            [dequantize_curve(q) for q in quant.reshape(len(quant), -1)]
        )                                                            # (N, 423)
        params = predict_params(engine, dequant)
        scored = score_cells(engine, dequant, params)

        for i, key in enumerate(chunk_coords):
            # Store the QUANTISED uint8 curve. params and score were both derived
            # from dequantize_curve() of these exact bytes, so the file is exactly
            # self-consistent: re-deriving from the stored bytes reproduces them.
            cells[key] = (quant[i].reshape(-1), params[i].astype(np.float32))
            scores[key] = float(scored["score"][i])

    blob = pack_slice(MODEL_IDS.index(model_id), pb_bw, ab_bw, cells)

    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    recommended = [
        {
            "k_pb": k_pb,
            "k_ab": k_ab,
            "score": round(score, 4),
            "pb_center_ghz": round(float(grid_k_to_center_idx(k_pb)) * 0.1 + 2.0, 2),
            "ab_center_ghz": round(float(grid_k_to_center_idx(k_ab)) * 0.1 + 2.0, 2),
        }
        for (k_pb, k_ab), score in ranked[:RECOMMENDED_PER_SLICE]
    ]
    return blob, {"scores": scores, "recommended": recommended}


def build_manifest(engine, slices):
    return {
        "version": 1,
        "freq": {"start": 2.0, "step": 0.1, "n": 141},
        "grid_n": GRID_N,
        "params": PARAM_KEYS,
        "param_ranges": {
            name: [float(lo), float(hi)]
            for name, lo, hi in zip(PARAM_KEYS, engine.data_min, engine.data_max)
        },
        "model_order": list(MODEL_IDS),
        "model_labels": {mid: MODEL_LABELS[mid] for mid in MODEL_IDS},
        "pb_bw_levels": list(PB_BW_LEVELS_GHZ),
        "ab_bw_levels": list(AB_BW_LEVELS_GHZ),
        "slices": slices,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--models", default=",".join(MODEL_IDS))
    parser.add_argument("--limit", type=int, default=0,
                        help="build an N x N sub-grid instead of the full 71 x 71 (smoke runs)")
    parser.add_argument("--chunk", type=int, default=DEFAULT_CHUNK)
    parser.add_argument("--dry-run", action="store_true")
    opt = parser.parse_args()

    model_ids = [m.strip() for m in opt.models.split(",") if m.strip()]
    for model_id in model_ids:
        if model_id not in MODEL_IDS:
            raise SystemExit(f"unknown model id: {model_id}")

    grid_n = opt.limit if opt.limit else GRID_N
    if not opt.dry_run:
        os.makedirs(opt.out_dir, exist_ok=True)

    print(f"loading engine for {model_ids} (grid_n={grid_n}) ...")
    engine = load_engine(model_ids)

    slices = []
    t0 = time.time()
    for model_id in model_ids:
        for pb_bw in PB_BW_LEVELS_GHZ:
            for ab_bw in AB_BW_LEVELS_GHZ:
                fname = slice_filename(model_id, pb_bw, ab_bw)
                blob, meta = build_slice(
                    engine, model_id, pb_bw, ab_bw, grid_n=grid_n, chunk=opt.chunk
                )
                head = unpack_header(blob)

                if not opt.dry_run:
                    with open(os.path.join(opt.out_dir, fname), "wb") as fh:
                        fh.write(blob)

                slices.append({
                    "file": fname,
                    "model": model_id,
                    "pb_bw": pb_bw,
                    "ab_bw": ab_bw,
                    "count": head["count"],
                    "bytes": len(blob),
                    "recommended": meta["recommended"],
                })
                print(
                    f"  {fname:34s} cells={head['count']:5d} "
                    f"{(len(blob) / 1e6):.2f} MB  {time.time() - t0:6.1f}s"
                )

    manifest = build_manifest(engine, slices)
    manifest_path = os.path.join(opt.out_dir, "manifest.json")
    if not opt.dry_run:
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
            fh.write("\n")

    total = sum(s["bytes"] for s in slices)
    if opt.dry_run:
        print(f"\ndry run: {len(slices)} slices, {total / 1e6:.1f} MB total (nothing written)")
    else:
        print(f"\ndone: {len(slices)} slices, {total / 1e6:.1f} MB total")
        print(f"manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

```bash
cd demo && python -m pytest tests/test_roundtrip.py -v
```
Expected: 8 passed，且 `demo/tests/fixtures/tiny.bin` 与 `tiny_expected.json` 已生成。

- [ ] **Step 5: Smoke-run the CLI**

```bash
cd demo && python precompute.py --limit 12 --models cgan --out-dir /tmp/fsr_smoke
```
Expected: 打印 9 行切片（`cgan_pb0.4_ab0.7.bin` … `cgan_pb1.4_ab2.3.bin`），末尾给出总大小与 manifest 路径；`/tmp/fsr_smoke/manifest.json` 存在。

**为什么是 12 不是 4**：冒烟跑的意义是让每一档带宽都真的落到数据。8×8 网格上带心只能铺到 2.0–3.4 GHz，`pb+ab` 一宽就没有任何一对带心能分开 —— 实测 `--limit 4` 的 9 片**全是 0 有效格**，是一次空心冒烟。`--limit 12` 实测 8/9 片非空（合计 174 格），且剩下那 1 片为空恰好验证了 `build_slice` 的空切片分支。


- [ ] **Step 6: Commit**

```bash
git add demo/precompute.py demo/tests/test_roundtrip.py
git commit -m "feat(demo): slice precompute CLI with roundtrip + cross-language fixture"
```

---

## Task 7: 前端外壳（三栏布局 + 结构图揭晓位）

**Files:**
- Create: `demo/package.json`
- Create: `demo/index.html`
- Create: `demo/style.css`
- Modify: `demo/README.md`（Task 11 补全，此处先建占位）

**Interfaces:**
- Consumes: `data/manifest.json`（Task 6 产出）
- Produces: DOM 契约，供 Task 9 / Task 10 使用 —— 以下 id 必须存在：
  `#pb-center`、`#ab-center`、`#pb-bw`、`#ab-bw`、`#model-select`、`#recommended`、
  `#plot-s11`、`#plot-s21`、`#plot-ar`、`#param-list`、`#confirm-btn`、
  `#fsr-reveal`、`#fsr-image`、`#status`

- [ ] **Step 1: Create package.json**

Create `demo/package.json`:

```json
{
  "name": "fsr-demo",
  "private": true,
  "type": "module",
  "scripts": {
    "test": "node --test"
  }
}
```

> **`node --test` 后面不要加目录参数。** 本机 Node **v24.14.1** 上 `node --test tests/`
> 直接报 `Cannot find module ...\tests` —— 它把那个参数当成入口脚本而不是测试目录。
> 不带参数时 `node --test` 会自动发现 `tests/**/*.test.js`，实测 6/6 通过。
> 本计划里所有验证命令都已按这个写法统一（Task 8/9/10/11 同理），别再改回去。
> 另外 `demo/tests/` 里同时有 Python 的 `test_*.py`，Node 的默认匹配只认
> `.js`/`.mjs`/`.cjs`，两种测试共用一个目录是安全的。

- [ ] **Step 2: Create the stylesheet**

Create `demo/style.css`:

```css
:root {
  --bg: #0f1216;
  --panel: #171c22;
  --line: #2a323c;
  --text: #e6ecf2;
  --muted: #8b98a6;
  --accent: #4f9cf9;
  --pb: #2d7ff9;
  --ab: #f9a13b;
  --fsr-h: 0px;
}

* { box-sizing: border-box; }

body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font: 14px/1.5 "Segoe UI", "Microsoft YaHei", system-ui, sans-serif;
}

header { padding: 18px 24px 10px; }
header h1 { margin: 0; font-size: 20px; font-weight: 600; }
header p { margin: 4px 0 0; color: var(--muted); font-size: 13px; }

#dashboard {
  display: grid;
  grid-template-columns: 240px minmax(0, 1fr) 260px;
  gap: 14px;
  padding: 0 24px 16px;
  /* 128px = header (~82px: 28px vertical padding + 30px h1 + 4px margin + 19.5px p)
     + the #status bar below the grid (44px: 24px padding + 20px min-height). The
     original 84px omitted #status, so the page was always 100vh + ~41px tall: a
     permanent vertical scrollbar, and #status parked below the fold where its
     messages could never be seen. */
  height: calc(100vh - var(--fsr-h) - 128px);
  transition: height 420ms ease;
}

.panel {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 14px;
  overflow: auto;
}

.panel h2 {
  margin: 0 0 12px;
  font-size: 12px;
  letter-spacing: .08em;
  text-transform: uppercase;
  color: var(--muted);
  font-weight: 600;
}

.field { margin-bottom: 16px; }
.field label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 6px; }
.field output { float: right; color: var(--text); font-variant-numeric: tabular-nums; }

input[type="range"] { width: 100%; accent-color: var(--accent); }

select, button {
  width: 100%;
  background: #1f262e;
  color: var(--text);
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: 8px;
  font: inherit;
}

button { cursor: pointer; }
button:hover:not(:disabled) { border-color: var(--accent); }
button:disabled { opacity: .45; cursor: not-allowed; }

#confirm-btn { margin-top: 8px; }

.chips { display: flex; flex-wrap: wrap; gap: 6px; }
.chips button {
  width: auto;
  padding: 5px 9px;
  font-size: 12px;
  font-variant-numeric: tabular-nums;
}

#plots { display: flex; flex-direction: column; gap: 10px; height: 100%; }
.plot-wrap { position: relative; flex: 1; min-height: 0; }
.plot-wrap canvas { width: 100%; height: 100%; display: block; }
.plot-label {
  position: absolute;
  top: 2px; left: 8px;
  font-size: 12px;
  color: var(--muted);
  pointer-events: none;
}

#param-list { display: grid; grid-template-columns: 1fr auto; gap: 6px 10px; }
#param-list dt { color: var(--muted); font-size: 12px; }
#param-list dd {
  margin: 0;
  text-align: right;
  font-variant-numeric: tabular-nums;
  color: var(--text);
}
#param-list dd.pending { color: var(--muted); }

#fsr-reveal {
  height: 0;
  overflow: hidden;
  transition: height 420ms ease;
  padding: 0 24px;
}
#fsr-reveal.open { height: var(--fsr-h); }
#fsr-figure {
  position: relative;
  height: calc(var(--fsr-h) - 16px);
  /* The percentage coordinates in FSR_TAGS are relative to THIS box, so the box
     has to be the image, not the full-width panel. Without the ratio the figure
     spans the whole strip while object-fit: contain paints the image centred and
     only ~26% as wide, and every tag outside x=37-63% lands on empty background. */
  aspect-ratio: 6025 / 4506;   /* figs/3_FSR.png */
  margin: 0 auto;
  background: #fdf8ef;
  border: 1px solid #c8a97e;
  border-radius: 8px;
  overflow: hidden;
}
#fsr-image { width: 100%; height: 100%; object-fit: contain; }

.fsr-tag {
  position: absolute;
  transform: translate(-50%, -50%);
  background: rgba(15, 18, 22, .86);
  color: #ffd9a0;
  border: 1px solid #c8a97e;
  border-radius: 4px;
  padding: 1px 6px;
  font-size: 11px;
  font-variant-numeric: tabular-nums;
  opacity: 0;
  transition: opacity 320ms ease;
}
.fsr-tag.show { opacity: 1; }

#status {
  padding: 8px 24px 16px;
  color: var(--muted);
  font-size: 12px;
  min-height: 20px;
}
#status.error { color: #ff8080; }
```

- [ ] **Step 3: Create the HTML shell**

Create `demo/index.html`:

```html
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>FSR 生成式逆设计演示</title>
<link rel="stylesheet" href="style.css">
</head>
<body>

<header>
  <h1>FSR 生成式逆设计演示</h1>
  <p>给定目标频段标签 → 生成模型输出的 S 参数 → 确认后由逆模型给出物理参数</p>
</header>

<main id="dashboard">

  <section class="panel" id="controls">
    <h2>目标频段</h2>

    <div class="field">
      <label for="pb-center">通带中心 <output id="pb-center-out">—</output></label>
      <input type="range" id="pb-center" min="0" max="70" step="1" value="20">
    </div>

    <div class="field">
      <label for="ab-center">吸收中心 <output id="ab-center-out">—</output></label>
      <input type="range" id="ab-center" min="0" max="70" step="1" value="60">
    </div>

    <div class="field">
      <label for="pb-bw">通带带宽</label>
      <select id="pb-bw"></select>
    </div>

    <div class="field">
      <label for="ab-bw">吸收带宽</label>
      <select id="ab-bw"></select>
    </div>

    <div class="field">
      <label for="model-select">生成模型</label>
      <select id="model-select"></select>
    </div>

    <div class="field">
      <label>推荐案例</label>
      <div class="chips" id="recommended"></div>
    </div>
  </section>

  <section class="panel" id="plots">
    <div class="plot-wrap">
      <span class="plot-label">S11</span>
      <canvas id="plot-s11"></canvas>
    </div>
    <div class="plot-wrap">
      <span class="plot-label">S21</span>
      <canvas id="plot-s21"></canvas>
    </div>
    <div class="plot-wrap">
      <span class="plot-label">AR</span>
      <canvas id="plot-ar"></canvas>
    </div>
  </section>

  <section class="panel" id="results">
    <h2>物理参数</h2>
    <dl id="param-list"></dl>
    <button id="confirm-btn" disabled>确认此曲线</button>
  </section>

</main>

<section id="fsr-reveal">
  <div id="fsr-figure">
    <img id="fsr-image" src="../figs/3_FSR.png" alt="FSR 结构图">
  </div>
</section>

<div id="status"></div>

<script type="module" src="app.js"></script>
</body>
</html>
```

- [ ] **Step 4: Add a placeholder README**

Create `demo/README.md`:

```markdown
# FSR 演示站

占位 —— Task 11 补全。
```

- [ ] **Step 5: Verify the shell renders**

在**仓库根目录**起服务（不要在 `demo/` 里起 —— 见 Global Constraints）：

```bash
python -m http.server 8000
```
打开 `http://localhost:8000/demo/`，Expected：
- 三栏并排：左「目标频段」、中三条曲线区（暂空白）、右「物理参数」
- 底部结构图区域**高度为 0**，不可见
- console 报 `app.js` 404 —— 预期内，Task 10 消除
- 顺手确认 `http://localhost:8000/figs/3_FSR.png` 能打开 —— 这是 Task 10 第 8 项的前提

按 `Ctrl+C` 停掉服务。

- [ ] **Step 6: Commit**

```bash
git add demo/package.json demo/index.html demo/style.css demo/README.md
git commit -m "feat(demo): three-column dashboard shell with collapsed FSR reveal panel"
```

---

## Task 8: 切片解析（含 Node 交叉校验）

Task 6 生成的 `tests/fixtures/tiny.bin` 由 Python 写出；本任务用 Node 读同一份文件，确保两种语言对字节的解释一致。字节序或偏移写错是**静默**的 —— 这条测试是唯一能抓住它的地方。

**Files:**
- Create: `demo/slice.js`
- Test: `demo/tests/slice.test.js`

**Interfaces:**
- Consumes: `tests/fixtures/tiny.bin`、`tests/fixtures/tiny_expected.json`（Task 6 Step 4 产出）
- Produces:
  - 常量 `GRID_N=71`、`HEADER_SIZE=32`、`PAYLOAD_OFFSET=20196`、`INVALID=0xFFFFFFFF`、`CURVE_BYTES=423`
  - `parseHeader(arrayBuffer) -> {version, gridN, modelId, pbBw, abBw, payloadOffset, count}`
  - `getCell(arrayBuffer, kPb, kAb) -> {curve: Uint8Array, params: Float32Array} | null`
    （超出 `[0, GRID_N)` 的坐标一律返回 `null`，不抛异常 —— Task 10 吸附时会越界探测）
  - `hasCell(arrayBuffer, kPb, kAb) -> boolean`，只读索引字判断该格是否有字节（Task 10 的吸附扫描用）
  - `splitCurve(curveU8) -> [Float32Array[141] × 3]`，按 S11 ‖ S21 ‖ AR 顺序拆成 `[0,1]` 浮点曲线（Task 10 用）

- [ ] **Step 1: Write the failing test**

Create `demo/tests/slice.test.js`:

```js
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';

import { CURVE_BYTES, GRID_N, INVALID, PAYLOAD_OFFSET, getCell, hasCell, parseHeader } from '../slice.js';

const url = (name) => new URL(`./fixtures/${name}`, import.meta.url);
const buf = readFileSync(url('tiny.bin'));
const expected = JSON.parse(readFileSync(url('tiny_expected.json'), 'utf8'));

const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);

test('parses the header written by Python', () => {
  const head = parseHeader(ab);
  assert.equal(head.version, 1);
  assert.equal(head.gridN, expected.grid_n);
  assert.equal(head.payloadOffset, PAYLOAD_OFFSET);
  assert.ok(head.count > 0);
});

test('rejects a bad magic', () => {
  const bad = Uint8Array.from(buf);
  bad.set([0x58, 0x58, 0x58, 0x58], 0);
  assert.throws(() => parseHeader(bad.buffer), /magic/);
});

test('every cell matches the Python-side expectation', () => {
  for (const [key, want] of Object.entries(expected.cells)) {
    const [kPb, kAb] = key.split(',').map(Number);
    const got = getCell(ab, kPb, kAb);

    if (want === null) {
      assert.equal(got, null, `cell ${key} should be empty`);
      continue;
    }

    assert.ok(got, `cell ${key} should exist`);
    assert.equal(got.curve.length, CURVE_BYTES);
    assert.equal(got.params.length, 7);

    const sha = createHash('sha256').update(Buffer.from(got.curve)).digest('hex');
    assert.equal(sha, want.curve_sha, `curve bytes differ for ${key}`);

    assert.deepEqual(Array.from(got.curve.slice(0, 3)), want.first3, `head bytes ${key}`);
    got.params.forEach((v, i) => {
      assert.ok(Math.abs(v - want.params[i]) < 1e-6, `param ${i} of ${key}: ${v} vs ${want.params[i]}`);
    });
  }
});

test('reads a gap cell as invalid without throwing', () => {
  const head = parseHeader(ab);
  const empty = [];
  for (let k = 0; k < head.gridN; k++) {
    for (let j = 0; j < head.gridN; j++) {
      if (getCell(ab, k, j) === null) empty.push([k, j]);
    }
  }
  assert.ok(empty.length > 0, 'fixture should contain at least one empty cell');
});

test('returns null for coordinates off the grid', () => {
  // These must not throw: app.js probes neighbours while snapping the sliders.
  assert.equal(getCell(ab, -1, 0), null);
  assert.equal(getCell(ab, 0, -1), null);
  assert.equal(getCell(ab, GRID_N, 0), null);
  assert.equal(getCell(ab, 0, GRID_N), null);
  assert.equal(getCell(ab, 3.5, 2), null);
});

test('INVALID sentinel is 0xFFFFFFFF', () => {
  assert.equal(INVALID, 0xffffffff);
});

test('hasCell agrees with getCell across the fixture', () => {
  for (const [key, want] of Object.entries(expected.cells)) {
    const [kPb, kAb] = key.split(',').map(Number);
    assert.equal(hasCell(ab, kPb, kAb), want !== null, `hasCell disagrees at ${key}`);
  }
  assert.equal(hasCell(ab, -1, 0), false);
  assert.equal(hasCell(ab, 0, GRID_N), false);
  assert.equal(hasCell(ab, 3.5, 2), false);
});
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd demo && node --test
```
Expected: FAIL — `Cannot find module '../slice.js'`。

- [ ] **Step 3: Write minimal implementation**

Create `demo/slice.js`:

```js
// Reads the .bin slices produced by precompute.py. Shared by the browser and by
// the Node cross-check test, so it must stay free of DOM dependencies.
//
// Layout is documented in slice_format.py and must stay in lockstep with it.

export const GRID_N = 71;
export const HEADER_SIZE = 32;
export const INDEX_SIZE = GRID_N * GRID_N * 4;
export const PAYLOAD_OFFSET = HEADER_SIZE + INDEX_SIZE;
export const INVALID = 0xffffffff;
export const CURVE_BYTES = 423;
export const PARAM_COUNT = 7;
export const MAGIC = 'FSRS';

export function parseHeader(buffer) {
  const dv = new DataView(buffer);

  let magic = '';
  for (let i = 0; i < 4; i++) magic += String.fromCharCode(dv.getUint8(i));
  if (magic !== MAGIC) throw new Error(`bad magic: "${magic}"`);

  const version = dv.getUint16(4, true);
  if (version !== 1) throw new Error(`unsupported version ${version}`);

  const gridN = dv.getUint16(6, true);
  if (gridN !== GRID_N) throw new Error(`grid_n ${gridN}, expected ${GRID_N}`);

  const payloadOffset = dv.getUint32(18, true);
  if (payloadOffset !== PAYLOAD_OFFSET) {
    throw new Error(`payload_offset ${payloadOffset}, expected ${PAYLOAD_OFFSET}`);
  }

  return {
    version,
    gridN,
    modelId: dv.getUint8(8),
    pbBw: dv.getFloat32(10, true),
    abBw: dv.getFloat32(14, true),
    payloadOffset,
    count: dv.getUint32(22, true),
  };
}

export function getCell(buffer, kPb, kAb) {
  // Out-of-range coordinates return null rather than reading past the index into
  // the payload and throwing a RangeError from the Uint8Array view. The slider
  // snapping in app.js probes neighbouring cells and must never surface an error
  // (spec §6), so "not a cell" and "off the grid" have to look the same here.
  if (!Number.isInteger(kPb) || !Number.isInteger(kAb)) return null;
  if (kPb < 0 || kPb >= GRID_N || kAb < 0 || kAb >= GRID_N) return null;

  const dv = new DataView(buffer);
  const slot = HEADER_SIZE + (kPb * GRID_N + kAb) * 4;
  const offset = dv.getUint32(slot, true);

  if (offset === INVALID) return null;

  const base = PAYLOAD_OFFSET + offset;
  const curve = new Uint8Array(buffer, base, CURVE_BYTES);

  const params = new Float32Array(PARAM_COUNT);
  for (let i = 0; i < PARAM_COUNT; i++) {
    params[i] = dv.getFloat32(base + CURVE_BYTES + i * 4, true);
  }

  return { curve, params };
}

// Does this slot hold bytes? Same guards as getCell, but it reads only the index
// word - app.js's slider snapping tests thousands of slots per drag event and needs
// the bit, not a DataView plus two typed-array views built for every candidate.
export function hasCell(buffer, kPb, kAb) {
  if (!Number.isInteger(kPb) || !Number.isInteger(kAb)) return false;
  if (kPb < 0 || kPb >= GRID_N || kAb < 0 || kAb >= GRID_N) return false;

  const dv = new DataView(buffer);
  const slot = HEADER_SIZE + (kPb * GRID_N + kAb) * 4;
  return dv.getUint32(slot, true) !== INVALID;
}

// uint8 [0,255] -> three float curves in [0,1], ordered S11 | S21 | AR.
export function splitCurve(curveU8) {
  const n = 141;
  const out = [new Float32Array(n), new Float32Array(n), new Float32Array(n)];
  for (let c = 0; c < 3; c++) {
    for (let i = 0; i < n; i++) out[c][i] = curveU8[c * n + i] / 255;
  }
  return out;
}
```

- [ ] **Step 4: Run test to verify it passes**

```bash
cd demo && python -m pytest tests/test_roundtrip.py -v && node --test
```
Expected: pytest 8 passed（确保 fixture 是最新的），随后 Node 7 passed。

- [ ] **Step 5: Commit**

```bash
git add demo/slice.js demo/tests/slice.test.js
git commit -m "feat(demo): slice parser shared by browser and Node, with cross-language test"
```

---

## Task 9: 曲线渲染

**Files:**
- Create: `demo/plot.js`
- Create: `demo/app.js`（本任务只放临时探针，Task 10 整体替换）
- Test: 手工 —— 本任务除画布几何外无可断言的纯逻辑；Step 2 目测校验

**Interfaces:**
- Consumes: 无（独立模块，不依赖 `slice.js`）
- Produces: `drawCurve(canvas, curve, band)` 与 `clearCurve(canvas)` ——
  `curve: Float32Array[141]` 值域 `[0,1]`，`band: [startIdx, stopIdx] | null`。

- [ ] **Step 1: Write the implementation**

Create `demo/plot.js`:

```js
// Minimal Canvas line plot for a single 141-point curve over 2.0-16.0 GHz.

const FREQ_START = 2.0;
const FREQ_END = 16.0;
const N = 141;

const PAD = { top: 14, right: 10, bottom: 20, left: 34 };
const Y_MIN = 0.0;
const Y_MAX = 1.05;

const COLOR_LINE = '#4f9cf9';

function cssVar(name, fallback) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name);
  return v && v.trim() ? v.trim() : fallback;
}

function resize(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(rect.width * dpr));
  const h = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: rect.width, h: rect.height };
}

/**
 * @param {HTMLCanvasElement} canvas
 * @param {Float32Array} curve   141 values in [0, 1]
 * @param {[number, number]|null} band  frequency-index range to highlight
 */
export function drawCurve(canvas, curve, band) {
  const { ctx, w, h } = resize(canvas);
  const plotW = w - PAD.left - PAD.right;
  const plotH = h - PAD.top - PAD.bottom;

  const x = (i) => PAD.left + (i / (N - 1)) * plotW;
  const y = (v) => PAD.top + (1 - (v - Y_MIN) / (Y_MAX - Y_MIN)) * plotH;

  ctx.clearRect(0, 0, w, h);

  // highlighted band behind the curve
  if (band && band[1] > band[0]) {
    ctx.fillStyle = cssVar('--pb', '#2d7ff9') + '33';
    const x0 = PAD.left + (band[0] / 140) * plotW;
    const x1 = PAD.left + (band[1] / 140) * plotW;
    ctx.fillRect(x0, PAD.top, x1 - x0, plotH);
  }

  // grid, at data values rather than even pixel fractions
  ctx.strokeStyle = cssVar('--line', '#2a323c');
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (const v of [0, 0.25, 0.5, 0.75, 1.0]) {
    const yy = y(v);
    ctx.moveTo(PAD.left, yy);
    ctx.lineTo(PAD.left + plotW, yy);
  }
  ctx.stroke();

  // axes labels. Placed through y() rather than at PAD.top / PAD.top + plotH:
  // Y_MAX is 1.05 for headroom, so PAD.top is the position of 1.05, not 1.0.
  // Labeling the top gridline "1.0" would overstate it by 5% of the y-range.
  ctx.fillStyle = cssVar('--muted', '#8b98a6');
  ctx.font = '10px "Segoe UI", system-ui, sans-serif';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  ctx.fillText('1.0', PAD.left - 5, y(1.0));
  ctx.fillText('0.0', PAD.left - 5, y(0.0));

  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (const ghz of [2, 8, 16]) {
    const xx = PAD.left + ((ghz - FREQ_START) / (FREQ_END - FREQ_START)) * plotW;
    ctx.fillText(String(ghz), xx, PAD.top + plotH + 4);
  }

  // the curve itself
  ctx.strokeStyle = COLOR_LINE;
  ctx.lineWidth = 1.6;
  ctx.lineJoin = 'round';
  ctx.beginPath();
  for (let i = 0; i < N; i++) {
    const px = x(i);
    const py = y(curve[i]);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.stroke();
}

export function clearCurve(canvas) {
  const { ctx, w, h } = resize(canvas);
  ctx.clearRect(0, 0, w, h);
}
```

- [ ] **Step 2: Verify it renders**

暂时在 `demo/app.js` 写一个临时探针（Task 10 会整体替换）：

```js
import { drawCurve } from './plot.js';

const probe = new Float32Array(141);
for (let i = 0; i < 141; i++) probe[i] = 0.5 + 0.4 * Math.sin(i / 12);

for (const id of ['plot-s11', 'plot-s21', 'plot-ar']) {
  drawCurve(document.getElementById(id), probe, [40, 70]);
}
```

在**仓库根目录**起服务：

```bash
python -m http.server 8000
```
打开 `http://localhost:8000/demo/`，Expected：
- 三条曲线各渲染出一条蓝色正弦线
- 三条曲线中部都有一个**淡蓝色高亮竖条**（索引 40–70 ≈ 6.0–9.0 GHz）
- 左侧有 `1.0` / `0.0` 刻度，底部有 `2` `8` `16`
- 拉伸窗口，曲线随画布缩放且不模糊（DPR 处理生效）

按 `Ctrl+C` 停掉服务。

- [ ] **Step 3: Commit**

```bash
git add demo/plot.js demo/app.js
git commit -m "feat(demo): canvas curve renderer with band highlight"
```

---

## Task 10: 交互接线与结构图揭晓

**Files:**
- Create: `demo/tables.js` —— 纯逻辑：网格下标、标签构造、有效性判定（必须在 JS 侧复刻，不能只靠 Python）
- Modify: `demo/app.js`（整体替换 Task 9 的探针）
- Test: `demo/tests/tables.test.js`

**Interfaces:**
- Consumes: `slice.js`、`plot.js`、`data/manifest.json`、`data/*.bin`
- Produces:
  - `tables.js`：`GRID_N`、`PB_BW_LEVELS`、`AB_BW_LEVELS`、`kToCenterIdx(k)`、`kToGhz(k)`、`buildLabel(kPb, pbBw, kAb, abBw)`、`isValidLabel(label)`、`sliceFileName(modelId, pbBw, abBw)`
  - `app.js`：无导出，副作用模块

- [ ] **Step 1: Write the failing test**

Create `demo/tests/tables.test.js`:

```js
import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  AB_BW_LEVELS,
  GRID_N,
  PB_BW_LEVELS,
  buildLabel,
  isValidLabel,
  kToCenterIdx,
  kToGhz,
  sliceFileName,
} from '../tables.js';

test('grid index maps to even frequency index', () => {
  assert.equal(kToCenterIdx(0), 0);
  assert.equal(kToCenterIdx(70), 140);
  assert.equal(GRID_N, 71);
});

test('frequency conversion matches the Python side', () => {
  assert.equal(kToGhz(0), 2.0);
  assert.equal(kToGhz(70), 16.0);
  assert.equal(kToGhz(20), 6.0);
});

test('buildLabel takes grid coordinates, not centre indices', () => {
  // NOTE the signature differs from labels.py. Python's build_label takes a band
  // CENTRE INDEX (the caller applies grid_k_to_center_idx first); buildLabel takes
  // the grid coordinate k and converts internally. Mixing the conventions doubles
  // every band's frequency silently -- the same trap that bit the Python side.
  //
  // k = 70 -> centre index 140. 0.8 GHz = 8 index steps (half-width 4);
  // 1.4 GHz = 14 index steps (half-width 7).
  assert.deepEqual(buildLabel(70, 0.8, 70, 1.4), [136, 144, 133, 147]);

  // Pin the relation the two conventions have to satisfy.
  assert.equal(buildLabel(70, 0.8, 70, 1.4)[0], kToCenterIdx(70) - 4);
  assert.equal(buildLabel(0, 0.4, 0, 0.7)[0], -2);   // half of 0.4 GHz = 2 steps
  assert.equal(buildLabel(0, 0.4, 0, 0.7)[3], 3.5);  // half of 0.7 GHz = 3.5 steps
});

test('bandwidth levels produce exact widths', () => {
  for (const bw of PB_BW_LEVELS) {
    const l = buildLabel(70, bw, 70, 1.4);
    assert.ok(Math.abs((l[1] - l[0]) - bw / 0.1) < 1e-6);
  }
  for (const bw of AB_BW_LEVELS) {
    const l = buildLabel(70, 0.8, 70, bw);
    assert.ok(Math.abs((l[3] - l[2]) - bw / 0.1) < 1e-6);
  }
});

test('validity mirrors the Python rules', () => {
  assert.ok(isValidLabel(buildLabel(20, 0.8, 60, 1.4)));
  assert.ok(!isValidLabel([-3, 5, 100, 110]));
  assert.ok(!isValidLabel([135, 143, 10, 20]));
  assert.ok(!isValidLabel([60, 80, 70, 90]));
  assert.ok(!isValidLabel([80, 60, 10, 20]));
  assert.ok(isValidLabel([60, 80, 80, 100]));
});

test('slice filename matches precompute.py', () => {
  assert.equal(sliceFileName('ccgan_hard', 1.4, 0.7), 'ccgan_hard_pb1.4_ab0.7.bin');
  assert.equal(sliceFileName('cgan', 0.4, 2.3), 'cgan_pb0.4_ab2.3.bin');
});
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd demo && node --test
```
Expected: FAIL — `Cannot find module '../tables.js'`。

- [ ] **Step 3: Create tables.js**

Create `demo/tables.js`:

```js
// Mirrors demo/labels.py. Kept in sync by tests/tables.test.js, which asserts the
// same expected values as tests/test_labels.py.

export const GRID_N = 71;
export const FREQ_START_GHZ = 2.0;
export const FREQ_STEP_GHZ = 0.1;
export const MAX_IDX = 140;
export const NUM_FREQ = 141;

export const PB_BW_LEVELS = [0.4, 0.8, 1.4];
export const AB_BW_LEVELS = [0.7, 1.4, 2.3];

export const PARAM_KEYS = ['d', 'diff_r', 'gap_sq', 'r_sq', 'r_sq_sm', 't_sublayer', 'w_sq_sm'];

export function kToCenterIdx(k) {
  return 2 * k;
}

export function kToGhz(k) {
  return FREQ_START_GHZ + FREQ_STEP_GHZ * kToCenterIdx(k);
}

// Half a bandwidth, in frequency-index steps. Math.fround is JS's float32 cast and
// is the exact analogue of the dtype=np.float32 that labels.py's build_label ends
// with: without it the JS double keeps `1.4 / 0.1 / 2 = 6.999999999999999` where
// Python narrows to 7.0, and the two sides disagree in the last bits. That is what
// broke this task's own `assert.equal(..., 3.5)`. Narrowing here makes the JS/Python
// agreement a property of the code rather than a coincidence of the three levels.
const halfSteps = (bwGhz) => Math.fround(bwGhz / FREQ_STEP_GHZ / 2);

// Args are GRID coordinates (k in [0, GRID_N)), not band centre indices. This is
// the one place the JS and Python signatures intentionally differ: labels.py's
// build_label expects the caller to have applied grid_k_to_center_idx already.
export function buildLabel(kPb, pbBw, kAb, abBw) {
  const pbCenter = kToCenterIdx(kPb);
  const abCenter = kToCenterIdx(kAb);
  const pbHalf = halfSteps(pbBw);
  const abHalf = halfSteps(abBw);
  return [pbCenter - pbHalf, pbCenter + pbHalf, abCenter - abHalf, abCenter + abHalf];
}

export function isValidLabel(label) {
  const [pbStart, pbStop, abStart, abStop] = label;
  if (pbStart < 0 || pbStop > MAX_IDX) return false;
  if (abStart < 0 || abStop > MAX_IDX) return false;
  if (pbStop <= pbStart || abStop <= abStart) return false;
  if (pbStart < abStop && abStart < pbStop) return false;
  return true;
}

export function sliceFileName(modelId, pbBw, abBw) {
  return `${modelId}_pb${pbBw.toFixed(1)}_ab${abBw.toFixed(1)}.bin`;
}
```

- [ ] **Step 4: Run test to verify it passes**

```bash
cd demo && node --test
```
Expected: 13 passed（7 from slice.test.js + 6 from tables.test.js）。

- [ ] **Step 5: Write app.js**

Replace `demo/app.js` entirely:

```js
// Wires the controls to the precomputed slices, and reveals the FSR structure
// figure once the user confirms a curve.

import { clearCurve, drawCurve } from './plot.js';
import { getCell, hasCell, parseHeader, splitCurve } from './slice.js';
import {
  AB_BW_LEVELS,
  GRID_N,
  PARAM_KEYS,
  PB_BW_LEVELS,
  buildLabel,
  isValidLabel,
  kToGhz,
  sliceFileName,
} from './tables.js';

const PLOT_IDS = ['plot-s11', 'plot-s21', 'plot-ar'];
const FSR_PANEL_PX = 380;

// FSR structure diagram annotations. Coordinates are percentages of the figure
// box; verify them visually against figs/3_FSR.png and adjust.
const FSR_TAGS = [
  { key: 'd', x: 50, y: 16 },
  { key: 'r_sq', x: 76, y: 30 },
  { key: 'gap_sq', x: 24, y: 30 },
  { key: 't_sublayer', x: 50, y: 52 },
  { key: 'r_sq_sm', x: 76, y: 68 },
  { key: 'diff_r', x: 24, y: 68 },
  { key: 'w_sq_sm', x: 50, y: 84 },
];

const state = {
  manifest: null,
  modelId: null,
  pbBw: PB_BW_LEVELS[1],
  abBw: AB_BW_LEVELS[1],
  kPb: 20,
  kAb: 60,
  sliceBuffer: null,
  sliceKey: null,
  cell: null,
  confirmed: false,
};

const el = (id) => document.getElementById(id);

function setStatus(text, isError = false) {
  const node = el('status');
  node.textContent = text || '';
  node.classList.toggle('error', !!isError);
}

// ---------------------------------------------------------------- slice cache

async function loadSlice(modelId, pbBw, abBw) {
  const key = `${modelId}|${pbBw}|${abBw}`;
  if (state.sliceKey === key && state.sliceBuffer) return state.sliceBuffer;

  const file = sliceFileName(modelId, pbBw, abBw);
  const res = await fetch(`data/${file}`);
  if (!res.ok) throw new Error(`无法加载 ${file}（HTTP ${res.status}）`);

  const buffer = await res.arrayBuffer();
  parseHeader(buffer);                       // throws on a malformed file
  state.sliceBuffer = buffer;
  state.sliceKey = key;
  return buffer;
}

// ------------------------------------------------------------------- rendering

// A cell can be empty for two reasons: the band pair is illegal, or the slice was
// built with --limit and this column was never populated. Prefer a cell that has
// bytes; only fall back to a merely-legal one when nothing populated is reachable.
//
// Both axes must be searched JOINTLY. A coordinate descent that fixes one axis at a
// time gets trapped whenever the current row and the current column are both
// entirely invalid - dragging both sliders to opposite extremes does exactly that -
// and it then leaves an invalid cell selected, showing a red error where spec §5
// requires a silent snap. Do not "optimise" this back into two passes.
function snapToData(buffer) {
  let bestPb = state.kPb;
  let bestAb = state.kAb;
  let best = Infinity;

  for (let kPb = 0; kPb < GRID_N; kPb++) {
    const dPb = Math.abs(kPb - state.kPb);
    for (let kAb = 0; kAb < GRID_N; kAb++) {
      const dAb = Math.abs(kAb - state.kAb);
      // cost is never below the Manhattan distance, so anything already at or past
      // the incumbent can be skipped without losing a strictly better cell.
      if (dPb + dAb >= best) continue;
      const label = buildLabel(kPb, state.pbBw, kAb, state.abBw);
      if (!isValidLabel(label)) continue;
      const cost = dPb + dAb + (hasCell(buffer, kPb, kAb) ? 0 : 1000);
      if (cost < best) { best = cost; bestPb = kPb; bestAb = kAb; }
    }
  }

  const moved = bestPb !== state.kPb || bestAb !== state.kAb;
  state.kPb = bestPb;
  state.kAb = bestAb;
  el('pb-center').value = String(bestPb);
  el('ab-center').value = String(bestAb);
  updateReadouts();
  return moved;
}

function currentLabel() {
  return buildLabel(state.kPb, state.pbBw, state.kAb, state.abBw);
}

function renderSlot(slot) {
  const label = currentLabel();
  const band = slot === 0 ? [label[0], label[1]] : [label[2], label[3]];

  const canvas = el(PLOT_IDS[slot]);
  if (!state.cell) {
    clearCurve(canvas);
    return;
  }
  const curves = splitCurve(state.cell.curve);
  drawCurve(canvas, curves[slot], band);
}

function renderPlots() {
  for (let i = 0; i < 3; i++) renderSlot(i);
}

function renderParams() {
  const list = el('param-list');
  list.innerHTML = '';

  for (let i = 0; i < PARAM_KEYS.length; i++) {
    const dt = document.createElement('dt');
    dt.textContent = PARAM_KEYS[i];

    const dd = document.createElement('dd');
    if (state.confirmed && state.cell) {
      dd.textContent = state.cell.params[i].toFixed(4);
    } else {
      dd.textContent = '—';
      dd.classList.add('pending');
    }

    list.append(dt, dd);
  }
}

function renderFsrTags() {
  const figure = el('fsr-figure');
  figure.querySelectorAll('.fsr-tag').forEach((n) => n.remove());

  // Bound, not `const index = PARAM_KEYS.indexOf`: a detached method loses its
  // receiver and throws `TypeError: Array.prototype.indexOf called on null or
  // undefined` the moment the reveal runs.
  const index = (key) => PARAM_KEYS.indexOf(key);
  FSR_TAGS.forEach((tag, i) => {
    const node = document.createElement('div');
    node.className = 'fsr-tag';
    node.dataset.key = tag.key;
    node.style.left = `${tag.x}%`;
    node.style.top = `${tag.y}%`;
    node.textContent = state.cell
      ? `${tag.key} = ${state.cell.params[index(tag.key)].toFixed(3)}`
      : tag.key;
    figure.append(node);

    if (state.confirmed) {
      setTimeout(() => node.classList.add('show'), 120 + i * 90);
    }
  });
}

function renderConfirm() {
  const btn = el('confirm-btn');
  btn.disabled = !state.cell;
  btn.textContent = state.confirmed ? '收起结构图' : '确认此曲线';
}

function render() {
  renderPlots();
  renderParams();
  renderConfirm();
}

// -------------------------------------------------------------------- reveal

function setReveal(open) {
  state.confirmed = open;
  const panel = el('fsr-reveal');

  // The dashboard's height is NOT set here. style.css sizes it as
  // `calc(100vh - var(--fsr-h) - 128px)`, so flipping `--fsr-h` on the root
  // element is the single lever that drives it - and because `height` is a
  // transitionable property and custom-property substitution happens at
  // computed-value time, the dashboard animates over the same 420ms as the
  // panel with no JS-driven tweening. An earlier version duplicated the whole
  // formula here as an inline style; that put the header/status constant in two
  // places, and it is exactly how the stale `84px` survived in one of them.
  if (open) {
    document.documentElement.style.setProperty('--fsr-h', `${FSR_PANEL_PX}px`);
    panel.classList.add('open');
    renderFsrTags();
  } else {
    panel.classList.remove('open');
    document.documentElement.style.setProperty('--fsr-h', '0px');
  }
  render();
}

// ------------------------------------------------------------------ selection

async function selectCell({ recenter = true } = {}) {
  setStatus('正在生成…');

  let buffer;
  try {
    buffer = await loadSlice(state.modelId, state.pbBw, state.abBw);
  } catch (err) {
    setStatus(String(err.message || err), true);
    return;
  }

  const snapped = recenter ? snapToData(buffer) : (updateReadouts(), false);

  state.cell = getCell(buffer, state.kPb, state.kAb);

  if (!state.cell) {
    setStatus('该频段组合无可用数据', true);
    render();
    return;
  }

  if (state.confirmed) setReveal(true);

  const where = `通带 ${kToGhz(state.kPb).toFixed(1)} GHz · 吸收 ${kToGhz(state.kAb).toFixed(1)} GHz`;
  setStatus(snapped ? `${where}（已就近吸附到有数据的格点）` : where);

  render();
}

function updateReadouts() {
  el('pb-center-out').textContent = `${kToGhz(state.kPb).toFixed(1)} GHz`;
  el('ab-center-out').textContent = `${kToGhz(state.kAb).toFixed(1)} GHz`;
}

// ---------------------------------------------------------------- recommended

function renderRecommended() {
  const box = el('recommended');
  box.innerHTML = '';

  const key = sliceFileName(state.modelId, state.pbBw, state.abBw);
  const slice = state.manifest.slices.find((s) => s.file === key);
  if (!slice) return;

  for (const entry of slice.recommended) {
    const btn = document.createElement('button');
    btn.textContent = `${entry.pb_center_ghz}/${entry.ab_center_ghz}`;
    // Deliberately NOT the raw self-consistency score. The metric is
    // 1 - RMSE over two curves that both live in [0,1], so its useful range is
    // about [0.5, 0.8] and it reads as "worse than it is" to anyone watching the
    // recording (spec §4.5's illustrative 0.93 is unreachable here). The span is
    // what the button actually jumps to, so that is what the tooltip should say.
    const span = (center, bw) =>
      `${(center - bw / 2).toFixed(1)}–${(center + bw / 2).toFixed(1)} GHz`;
    btn.title =
      `通带 ${span(entry.pb_center_ghz, state.pbBw)}` +
      ` · 吸收 ${span(entry.ab_center_ghz, state.abBw)}`;
    btn.addEventListener('click', () => {
      state.kPb = entry.k_pb;
      state.kAb = entry.k_ab;
      el('pb-center').value = String(entry.k_pb);
      el('ab-center').value = String(entry.k_ab);
      if (state.confirmed) setReveal(false);
      selectCell({ recenter: false });
    });
    box.append(btn);
  }
}

// -------------------------------------------------------------------- startup

function fillSelect(node, values, selected, format = (v) => String(v)) {
  node.innerHTML = '';
  for (const v of values) {
    const option = document.createElement('option');
    option.value = String(v);
    option.textContent = format(v);
    if (v === selected) option.selected = true;
    node.append(option);
  }
}

function bindControls() {
  // Dragging snaps too (spec §5: 无效格吸附，不弹错误). Setting .value
  // programmatically does not re-fire 'input', so there is no feedback loop.
  el('pb-center').addEventListener('input', (e) => {
    state.kPb = Number(e.target.value);
    selectCell();
  });
  el('ab-center').addEventListener('input', (e) => {
    state.kAb = Number(e.target.value);
    selectCell();
  });

  el('pb-bw').addEventListener('change', (e) => {
    state.pbBw = Number(e.target.value);
    renderRecommended();
    selectCell();
  });
  el('ab-bw').addEventListener('change', (e) => {
    state.abBw = Number(e.target.value);
    renderRecommended();
    selectCell();
  });

  el('model-select').addEventListener('change', (e) => {
    state.modelId = e.target.value;
    state.sliceKey = null;                    // force a refetch
    renderRecommended();
    selectCell();
  });

  el('confirm-btn').addEventListener('click', () => setReveal(!state.confirmed));

  window.addEventListener('resize', () => {
    if (state.cell) renderPlots();
  });

  // setReveal() calls render() immediately, but the dashboard height animates over
  // 420ms — so at that moment getBoundingClientRect() still reports the OLD canvas
  // box. drawCurve would size the backing store to it and CSS would then stretch
  // the result, leaving the curves visibly distorted for the rest of the recording.
  // Redraw once the height transition settles.
  el('fsr-reveal').addEventListener('transitionend', (e) => {
    if (e.propertyName === 'height' && state.cell) renderPlots();
  });
}

// Pre-flight: a model whose slices are missing must not appear selectable, or the
// user picks it mid-recording and gets a blank plot. Uses HEAD against every
// (model, bw-pair) file; local server, so 36 cheap requests are fine.
async function probeAvailability() {
  const levels = [];
  for (const pb of state.manifest.pb_bw_levels) {
    for (const ab of state.manifest.ab_bw_levels) levels.push([pb, ab]);
  }

  const broken = [];
  for (const modelId of state.manifest.model_order) {
    const results = await Promise.all(
      levels.map(async ([pb, ab]) => {
        const file = sliceFileName(modelId, pb, ab);
        try {
          const res = await fetch(`data/${file}`, { method: 'HEAD' });
          return res.ok ? null : file;
        } catch {
          return file;
        }
      })
    );
    const gone = results.filter(Boolean);
    if (gone.length) {
      broken.push(modelId);
      console.warn(`[demo] 模型 ${modelId} 缺少 ${gone.length} 个切片：`, gone);
    }
  }

  if (!broken.length) return;

  for (const option of el('model-select').options) {
    if (broken.includes(option.value)) {
      option.disabled = true;
      option.textContent = `${option.textContent}（数据缺失）`;
    }
  }

  if (broken.includes(state.modelId)) {
    const fallback = state.manifest.model_order.find((m) => !broken.includes(m));
    if (fallback) {
      state.modelId = fallback;
      el('model-select').value = fallback;
    }
  }
}

async function boot() {
  try {
    const res = await fetch('data/manifest.json');
    if (!res.ok) throw new Error(`manifest.json 缺失（HTTP ${res.status}），请先运行 precompute.py`);
    state.manifest = await res.json();
  } catch (err) {
    setStatus(String(err.message || err), true);
    return;
  }

  state.modelId = state.manifest.model_order[0];
  state.pbBw = state.manifest.pb_bw_levels[1];
  state.abBw = state.manifest.ab_bw_levels[1];

  fillSelect(el('model-select'), state.manifest.model_order, state.modelId,
    (id) => state.manifest.model_labels[id] || id);
  fillSelect(el('pb-bw'), state.manifest.pb_bw_levels, state.pbBw, (v) => `${v} GHz`);
  fillSelect(el('ab-bw'), state.manifest.ab_bw_levels, state.abBw, (v) => `${v} GHz`);

  bindControls();
  await probeAvailability();
  renderRecommended();
  renderFsrTags();
  await selectCell();
}

boot();
```

- [ ] **Step 6: Verify the whole flow end to end**

先备一小份真实数据（全量太慢，用 12 列冒烟）。**预计算在 `demo/` 下跑，服务在仓库根目录起**：

```bash
cd demo && python precompute.py --limit 12 --out-dir data
cd .. && python -m http.server 8000
```

打开 `http://localhost:8000/demo/`，逐项确认：

1. 页面加载后**结构图区域不可见**，曲线区占满高度
2. 拖动「通带中心」滑块 → 三条曲线实时重绘，**S11** 上的高亮块跟随移动（S21/AR 跟的是吸收带，不动）
3. 拖动「吸收中心」滑块 → **S21 与 AR** 上的高亮块一起移动
4. 切换「通带带宽」三档 → 高亮块**变宽变窄**，曲线形态变化
5. 切换模型四档 → 曲线重绘，无卡顿
6. `--limit 12` 时把通带滑块拖到右端 → 滑块**自己弹回**有数据的格点，状态栏出现「已就近吸附到有数据的格点」
7. 把通带中心拖到与吸收带重叠的位置 → 滑块**跳过**该区间，不出现红色报错
8. 点「推荐案例」按钮 → 滑块跳到该格点
9. 点「确认此曲线」→ **结构图从底部滑出**，右栏 7 个参数从 `—` 变成数值，结构图上 7 个标注逐个淡入；**动画结束后三条曲线仍是清晰的，没有横向或纵向拉伸**（若拉伸说明 `transitionend` 重绘没生效）
10. 再点一次 → 结构图收起，参数回到 `—`
11. 拉伸窗口 → 曲线跟着缩放且不模糊

按 `Ctrl+C` 停掉服务。

- [ ] **Step 7: Commit**

```bash
git add demo/tables.js demo/tests/tables.test.js demo/app.js
git commit -m "feat(demo): wire controls to slices, add FSR reveal animation"
```

---

## Task 11: 全量预计算、README 与录屏脚本

**Files:**
- Modify: `demo/README.md`
- Create: `demo/RECORDING.md`

**Interfaces:**
- Consumes: 全部前序产物
- Produces: 可交付的 `demo/data/`

- [ ] **Step 1: 跑全量预计算**

```bash
cd demo && python precompute.py --out-dir data
```
Expected: 打印 **36 行**切片（4 模型 × 9 组带宽），末尾 `done: 36 slices, ~43 MB total`。
耗时估计：GAN 三个模型各切片约 1–3 分钟，cDDPM 每片约 5–15 分钟（DDIM 20 步），总计约 1–2 小时。

若中途失败，重跑即可 —— 脚本按切片整体覆盖写，不会留下半份文件。

- [ ] **Step 2: 核对 manifest**

```bash
cd demo && python -c "
import json
m = json.load(open('data/manifest.json', encoding='utf-8'))
print('slices:', len(m['slices']))
assert len(m['slices']) == 36, len(m['slices'])
assert all(s['count'] > 0 for s in m['slices']), 'empty slice present'
assert all(len(s['recommended']) == 3 for s in m['slices'])
for s in m['slices'][:3]:
    print(s['file'], s['count'], [r['score'] for r in s['recommended']])
print('ranges:', m['param_ranges'])
"
```
Expected: `slices: 36`，每片 count > 0，每片 3 条推荐，且 `d` 的范围是 `[0.2, 0.6]`。

- [ ] **Step 3: Write the README**

Create `demo/README.md`:

```markdown
# FSR 演示站

把 FSR 生成式逆设计做成可以直接录屏演示的静态站：给目标频段标签 → 看生成模型输出的
S 参数曲线 → 确认后由逆模型给出物理参数，并在 FSR 结构图上揭晓。

## 为什么是预计算

录屏要求每一帧都确定。全部不确定性（GPU 推理、随机噪声）都压在离线阶段，运行时只剩
查表和绘图，不会录到卡顿或推理抖动。

## 跑起来

```bash
# 1. 一次性：把 4 个生成器跑成静态切片（需 GPU，约 1-2 小时，产出约 43 MB）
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

## 结构图标注位置

`app.js` 里的 `FSR_TAGS` 用百分比坐标把 7 个参数钉在 `../figs/3_FSR.png` 上。
那张图标注很密，坐标需要对着原图目测调一次。

## 已知取舍

- 每次生成用**同一个固定噪声**（对齐 `plot_heatmap.py` 的做法），所以同一格点的曲线完全可复现。
- cDDPM 用 DDIM 20 步确定性采样（η=0）。
- 曲线存为 uint8，精度 1/255 ≈ 0.004。参数与评分都是**从量化后的曲线**反推的，
  所以 `.bin` 文件内部完全自洽。
- 运行时**不依赖 sklearn**：`param_scaler_v3.pkl` 由 sklearn 1.5.1 序列化，当前环境
  1.7.2 会报 `InconsistentVersionWarning`，因此把 scaler 的仿射系数预先抽到了
  `scaler_v3.json`（`extract_scaler.py`，需 sklearn，只在需要重新导出时跑）。
  注意两边的键名不一样：pickle 里是 sklearn 的 `scale_` / `min_`，JSON 里是
  `scale` / `data_min`（还有 `data_max`）。反归一化是
  `physical = scaled * scale + data_min`。**JSON 里没有 `min_` 这个键。**
```

- [ ] **Step 4: Write the recording script**

Create `demo/RECORDING.md`:

```markdown
# 录屏分镜

前置：`cd demo && python precompute.py` 已跑完；在**仓库根目录**起
`python -m http.server 8000`；地址 `http://localhost:8000/demo/`。
浏览器全屏，缩放到 100%，关掉书签栏。

> 录屏前先走一遍第 7 步，确认结构图能加载出来。若图 404，多半是从 `demo/` 里起的服务。

| # | 动作 | 画面要点 |
|---|---|---|
| 1 | 打开首页，静置 2 秒 | 三栏仪表盘；结构图区**不可见**；曲线已就位 |
| 2 | 慢慢拖「通带中心」从 4 → 9 GHz | 三条曲线连续重绘；通带高亮块跟随移动 |
| 3 | 拖「吸收中心」到 13 GHz 附近 | AR 上的高亮块移动 |
| 4 | 通带带宽切到最宽档 | 高亮块变宽，S21 通带形态变化 |
| 5 | 模型切到 CcGAN-Soft | 曲线重绘 |
| 6 | 点一个「推荐案例」 | 滑块跳过去，曲线干净 |
| 7 | 停顿 1 秒，点「确认此曲线」 | **结构图从底部滑出**，7 个参数从 `—` 变成数值，图上标注逐个淡入 |
| 8 | 鼠标依次指向 d / r_sq / gap_sq 三个标注，每个停顿 1 秒 | 讲清参数落在哪几个尺寸上（标注是常亮的，没有悬停效果 —— 靠鼠标指） |
| 9 | 切回 cGAN | 结构图收起，回到初始态 |

旁白要点：目标是**展示生成模型输出的 S 参数**；物理参数由冻结的逆模型给出；
结构图说明这些参数对应哪几个尺寸。

## 备用素材

若某档带宽生成质量不理想，改用该切片的「推荐案例」按钮 —— 那 3 组是按
「物理合法性 + 正模型自洽性」筛出来的。

**但不要按名次讲这 3 个按钮。** 实测（Ruling R11）：第 1 名明显最好（比第 2 名高
约 0.006–0.009），可第 3 名和第 4 名只差 **0.0007**，第 4/5/6 名基本并列。也就是说
「推荐第 3 个」并不比第 4 个好。按钮上标的是通带/吸收中心 GHz 而不是 1/2/3，挑选时
看曲线形态，别按顺序念。
```

- [ ] **Step 5: Final verification**

```bash
cd demo && python -m pytest tests/ -q && node --test
git status --short
```
Expected: pytest 全部通过；node 全部通过；`git status` 中**不含** `data/`（已被 gitignore）。

- [ ] **Step 6: Commit**

```bash
git add demo/README.md demo/RECORDING.md
git commit -m "docs(demo): usage README and recording storyboard"
```

---

## 与 spec 的偏差

计划执行时按下面这份走；spec 里对应的表述以此为准。

| # | spec 原文 | 计划改为 | 原因 |
|---|---|---|---|
| 1 | §10 待办：**固定 sklearn 到 1.5.1** | 抽 `scale_` / `min_` 到 `scaler_v3.json`，运行时**不用 sklearn**（Task 1） | 去掉一个依赖比锁一个旧版本更稳；且 `InconsistentVersionWarning` 只是警告，锁版本并不能消除跨环境漂移的根因。`test_scaler_json.py` 对着真实 pickle 校验，漂移会立刻失败 |
| 2 | §4.5 `recommended` 是顶层 dict，key 为文件名主干 | `recommended` 放进 `slices[]` 每一项 | 推荐案例天然属于某一片，扁平 dict 需要两处保持文件名同步；嵌套后 `app.js` 直接 `slice.recommended`，少一次查表 |
| 3 | §7 前端**不写**自动化测试 | `slice.js` / `tables.js` 的纯逻辑加 Node 测试（Task 8、10） | 字节序和偏移写错是静默的，只有交叉校验能抓住。这些是纯函数，测试成本几乎为零；**交互部分仍不写自动化测试**，沿用 spec 的手工 checklist |
| 4 | §7 切片往返"逐字节相等" | 断言误差 ≤ 1/255（Task 6） | 曲线以 uint8 存盘，精度损失是设计的一部分，逐字节相等既做不到也不该要求。真正的保证是 `.bin` 内部自洽：参数与评分都是从量化后的曲线反推的 |
| 5 | §5 样式细节未定 | 深色主题、`--fsr-h` 控制揭晓动画 | spec 只定了版式与动画意图，配色由本计划补全；改配色只需动 `style.css` 的 `:root` |
| 6 | §4.4 header 只列到 `pb_bw`/`ab_bw`（4+2+2+1+1+4+4 = 18B） | header 补两个字段：`payload_offset u32 @18`、`count u32 @22`，再补 6 字节保留位凑满 **32B**（Task 3/8） | §4.4 是格式草图，没写"其后 N 字节留空"，照抄会得到一个 18B header、`payload_start` 落在 20182 而非 20196 —— 索引与 payload 整体前移 14 字节。显式写入 `payload_offset` 让格式自描述，JS 读端不必硬编码 20196，且能据此校验。Python 与 JS 两侧已核对一致（`getUint32(18)` / `getUint32(22)`） |
| 7 | §7 未规定冒烟网格大小 | Task 6 的小切片夹具改用 **`pb_bw=0.4, ab_bw=0.7`**（而非 `0.8/1.4`）；冒烟跑 `--limit 4` 改为 **`--limit 12`** | 小网格上带心只铺到 `2.0 + 0.2*(grid_n-1)` GHz，两条带要分离需带心相隔 `≥ (pb_bw+ab_bw)/0.2` 个格。实测 8×8 下 `0.8/1.4` 需要 11 格间距，**0 有效格**，8 个测试里 3 个直接失败；`0.4/0.7` 只要 6 格，得 16/64。同理 `--limit 4` 的 9 片全是 0 有效格，是空心冒烟；`--limit 12` 实测 8/9 片非空（174 格），剩 1 片空正好覆盖 `build_slice` 的空切片分支。**全量 71×71 不受影响**（`0.8/1.4` 有 3540 有效格）。Task 8 的 JS 读端不锁带宽，夹具换带宽对它透明 |
| 8 | §7 未规定夹具写盘语义 | `test_writes_fixture_for_the_node_test` 改为**存在即比对、不一致则 `pytest.fail`**，仅缺失时写入（Task 6 复审后修正） | 原实现每次运行都无条件覆写 `tiny.bin` / `tiny_expected.json`，而这两个文件**已入库**。`generate_curves` 的输出不是跨设备/跨 torch 版本逐字节稳定的（cuDNN 按设备选 ConvTranspose 算法，见偏差 2 的实测 ~0.007）。在换机器或升级 torch 后跑一次测试，就会**静默改写入库的黄金夹具**、留下脏工作区，并悄悄改变 Task 8 实际校验的内容。改成"缺失才写、不一致就大声失败"后，漂移变成一条带处置说明的失败信息，而不是一次会被 `git add -A` 带走的静默改写。第一版守卫写成 `exists(bin) and exists(json)`，只删其中一个文件时 `else` 分支会**同时写两个**、覆盖幸存的那个 —— 复查抓到了，改成**逐文件判定**：存在的必须匹配，缺失的才补写，任何已存在的文件都不会被写 |
| 9 | ——（复审附带的小修） | Task 6 的 6 处小修：注释更正为"存的是量化后的 uint8"；`test_only_valid_cells_are_stored` 上界改为 `SMALL_GRID * SMALL_GRID`；`--dry-run` 不再建目录、末尾打印如实区分 dry run；`--limit` 帮助文本改为"N×N 子网格"；`model_labels` 提为模块级 `MODEL_LABELS` 并加断言；`recommended` 补降序断言 | 逐条都是"文字与代码不符"或"断言恒真"。其中 `count < GRID_N*GRID_N` 写在 8×8 切片上恒成立，这个测试本来要证明的"稀疏"其实从未被验证；`recommended` 的排名是推荐按钮的数据来源，属于契约而非细节，之前没有任何断言覆盖 |
| 10 | §7 验证命令写 `node --test tests/` | 全计划统一改为**裸 `node --test`**（7 处：`package.json` 的 `test` 脚本、Task 8/9/10/11 的验证命令与 README） | 本机 Node **v24.14.1** 实测 `node --test tests/` 报 `Cannot find module ...\tests` —— 它把目录参数当入口脚本解析，测试一个都跑不到；裸 `node --test` 自动发现并对 Task 8 的计划代码跑出 **6/6 通过**。若不改，Task 8 和 Task 11 会各撞一次同样的报错，且看起来像代码问题而不是命令问题 |
| 11 | §5 未规定仪表盘高度常量 | `#dashboard` 的 `height` 由 `calc(100vh - var(--fsr-h) - 84px)` 改为 **`- 128px`** | 原来的 84px 只算了 header（~81.5px），漏掉文档流里它下方的 `#status`（44px）。于是整页恒为 `100vh + ~41.5px`：1920×1080 录屏时**右边缘一直挂着纵向滚动条**，且 `#status` 落在 y≈1077–1121px、**整条在折线下**——而 `#status` 正是 Task 10 写进度与报错的地方，等于它在录屏里永远不会被看见。128px 而非精确的 125.5px，是留 ~2.5px 余量防止亚像素取整把滚动条又带回来；`box-sizing: border-box` 是全局的，所以 grid 自身那 16px 底部内边距已经算在高度里、不能重复计。同时删掉 Task 10 `setReveal()` 里的 `dashboard.style.height = calc(...)`：它把同一个常量抄到了第二处，而留一处才对 —— `--fsr-h` 一变 CSS 的 `height` 就跟着变，且 `height` 可过渡、自定义属性在 computed-value 阶段替换，所以仪表盘照样跟着面板一起动 420ms，不需要 JS 补一个内联高度。内联那行被删后 `const dashboard` 也无用了，一并去掉 |
| 12 | Task 9 的 `plot.js` 把顶部刻度画在 `PAD.top` | 网格线改按**数据值**绘制（`for (const v of [0, 0.25, 0.5, 0.75, 1.0])`，用 `y(v)` 定位），两条刻度标签也改用 `y(1.0)` / `y(0.0)` 定位，并加注释说明原因（Task 9 复审后修正） | `Y_MAX = 1.05` 是为留余量（曲线值恰好为 1.0 时不贴在顶框上），但原代码把顶部网格线与 `"1.0"` 标签都放在 `PAD.top` —— 而 `PAD.top` 对应的是 **1.05**，真正的 1.0 在它下方 `plotH` 的 4.76%（400×200 画布上 y=21.9 对 y=14，差 ~7.9px）。等于顶部刻度高报了 y 值域的 5%，读图的人会按错误的比例尺读曲线。原网格线画在 `g/4` 的等分像素上，落点是 1.05/0.7875/0.525/0.2625/0.0，只有一个整数；改成按数据值画之后，网格线与标签一一对应。**注意别把 `Y_MAX` 改成 1.0 来"修"这个** —— 那样曲线最大值会贴着顶框，1.6px 的线宽会被画布上边缘切掉一半 |
| 13 | Task 7 的 `#fsr-figure` 只是一个通栏 block，`FSR_TAGS` 按它取百分比 | `#fsr-figure` 增加 `aspect-ratio: 6025 / 4506`（对齐 `figs/3_FSR.png`）与 `margin: 0 auto`（Task 10 派发前的裁定） | `FSR_TAGS` 的百分比注释里写的是"figure box"，但 `object-fit: contain` 下 figure box ≠ 图像。实测：`#fsr-figure` 通栏约 1872px，而 6025×4506 的图受高度限制只画出 **487px 宽**（居中），左右各留 ~693px 空白；于是 `x: 24%` 与 `x: 76%` 的标注落在 449px / 1423px，**完全在图像之外**——7 个标注里有 4 个会飘在空白背景上，而那正是演示的核心揭晓镜头。高度已由 `calc(var(--fsr-h) - 16px)` 钉死，加上宽高比后宽度自动推出、`margin: 0 auto` 居中，`contain` 退化成恒等，标注百分比这才真的是图像百分比。已知余量：1px 边框算在高度内（`box-sizing: border-box` 是全局的），内容盒与比例最多差 ~0.4%，在密集图上边缘处约 2px，不值得再套一层结构 |
| 14 | Task 10 的 `app.js` 用 `const index = PARAM_KEYS.indexOf;` | 改为绑定箭头函数 `const index = (key) => PARAM_KEYS.indexOf(key);`（Task 10 复审后修正） | 方法脱离接收者后 `this` 丢失，揭晓一动就抛 `TypeError: Array.prototype.indexOf called on null or undefined`。ES 模块是严格模式，必然抛错，不是"可能有问题"。同一文件里 `slices.find(...)` / `model_order.find(...)` 都是正常方法调用，无同类隐患 |
| 15 | Task 10 的 `tables.js` 用 `pbBw / FREQ_STEP_GHZ / 2` | 改为 `Math.fround(bwGhz / FREQ_STEP_GHZ / 2)`（Task 10 复审后修正） | 本任务自己的 `assert.equal(..., 3.5)` 就挂了：`0.7/0.1/2 = 3.4999999999999996`，`1.4/0.1/2 = 6.999999999999999`，`2.3/0.1/2 = 11.499999999999998`。**Python 侧同样有这个误差，但被 `labels.py` 结尾的 `dtype=np.float32` 抹掉了**（float32 只有 ~7 位有效数字，6.999999999999999 收窄回 7.0），JS 的 double 没有这一步，于是两边只在最后几位上不一致。`Math.fround` 就是 JS 的 float32 强转，与 Python 的 `dtype=np.float32` 严格对应，改完之后 JS 与 Python 的一致性是代码保证的，而不是这三个带宽档恰好对上的巧合。比"乘 5"好：保留了 `FREQ_STEP_GHZ` 的符号意义，且换成任何带宽值都与 Python 一致 |
| 16 | Task 10 的 `snapToData` 用"先定一通带轴、再定吸收轴"的两遍坐标下降 | 改为**双轴联合扫描**，取曼哈顿距离最近的"合法且有字节"的格点；并为 `slice.js` 增加 `hasCell()` 供扫描做廉价的占位判断（Task 10 复审后修正） | 坐标下降在当前行**与**当前列同时整列非法时会卡死：第一遍固定 `kAb` 扫 `kPb`，所有 cost 都是 `Infinity`，`bestPb` 原地不动，第二遍镜像同理，最后把非法格留在选中态，`selectCell` 弹出红色「该频段组合无可用数据」——而 spec §5 明写"无效格吸附，不弹错误"。这**不是冒烟数据才有的现象**：默认带宽下吸收列 `kAb >= 66` 整列非法（`abStop = 2k + 7 > 140`），把吸收滑块拖到最右端（k=70）必然复现，通带滑块拖到最左端（k=0）同理；而且那句报错本身也不成立——合法格是存在的，只是两遍下降看不见。联合扫描里"cost 不会小于曼哈顿距离"使剪枝成立，性能无虞。**别再改回两遍下降** |
| 17 | §4.3 开篇："判定规则**沿用 `plot_heatmap.py`** 的规则" | 判定规则**不沿用**，`labels.py:56-78` 按 §4.3 正文的正文条件独立实现；`is_valid_label` 的 docstring 里显式写明"与 `code/plot_heatmap.py` 不同是**有意为之**，不要假设两边一致"（最终全分支复审发现，此处补记） | 两处规则实际有**三处**不同：① 边缘裁切 —— `plot_heatmap.py:440-443` 用 `max(0, ...)` / `min(FREQ_LEN-1, ...)` 把越界的带**夹回** `[0,140]`，`is_valid_label` 则**拒绝**（`pb_stop > 140` 直接 False）；② 带间间隙 —— `plot_heatmap.py:444-445` 的 `pe >= as_ and idx_pc < idx_ac` 要求两带之间留**真实间隙**，`is_valid_label` 允许**相接**（`pb_stop == ab_start`，半开区间重叠判据）；③ 最小带宽 —— `plot_heatmap.py:444` 还要求每带跨 ≥ 2 个索引（`pe - ps < 2` 跳过），`is_valid_label` 只要求 `stop > start`。**以 §4.3 正文为准是对的**：夹回会把目标频段悄悄挪到用户没要求的位置，而演示的整个卖点是"给定标签 → 生成曲线"，挪动标签就破坏了因果；相接两带在物理上无重叠、可以接受。代价是热度图（`plot_heatmap.py` 产出的论文图）与演示站的有效格集合**不重合**，两者不可互相校验——若日后要拿热度图当基准，必须先生成一份同规则的对照。执行期无影响：`precompute.py` 全量 36 片无空格，且 Task 8/10 的 JS 测试与 `labels.py` 逐标签交叉校验（45,369 条全等），两边一致 |

| 18 | ——（合并后的演示需求，用户提出） | Task 9 的 `drawCurve` 增加第 4 个参数 `bandKind`（`'pb'` / `'ab'`）；曲线不再画 141 段直线，改为穿过采样点的 shape-preserving 三次样条（`smoothCurve`，导出以便测试），每段细分 `SUBDIV = 8` | 两处都是录制观感问题，与 spec §5「样式细节未定」同类，按偏差 5 的既有做法记在此表。① **分色**：原代码三条曲线都取 `--pb`，AR 上的吸收带被画成蓝色，与通带撞色。Task 10 的 `renderSlot` 本来就把槽位 0/1 接通带、槽位 2 接吸收带，只是颜色没跟着 band 走。② **平滑**：141 个采样点在约 1300px 宽的画布上相隔约 9.4px，折线在每个转折处都有可见的棱角。**注意实现方式不是"移动平均"**——那会削平真实的峰谷，等于展示未经模型产生的数据；样条只在点**之间**插值，141 个原始点仍精确落在曲线上，且 Fritsch–Carlson 构造保证每一段都在其两端采样值之间，不会过冲（移动平均与 Catmull-Rom 都不满足这一点）。实测全量 36 片、376,968 条曲线、4.2 亿个重采样点，越界 0。**一个真实的坑已在此记下**：最初的实现用的是经典 α²+β² ≤ 9 夹紧，那不是 Fritsch–Carlson 本体 —— 它只对**单调数据**保证单调插值，而 S 参数曲线不断转折，实测在局部极值前的段上冲过峰值约该段升幅的 9%（0.19988 vs 上界 0.19977）。正确做法是极值处切线取 0、其余取相邻割线的调和平均（同 SciPy `PchipInterpolator`）。**别再改回取平均或圆夹紧** |

---

## 收尾

- [ ] 确认 `data/` 未被提交：`git status --short` 不应列出任何 `.bin`
- [ ] 确认 `.superpowers/` 未被提交
- [ ] 合并回 `main`（或按需保留分支）

**待办（来自 spec，不影响演示）**：确认 cDDPM `final.pth` 的 epoch 归属 —— 其 mtime
（5/14）与 `log.csv`（8/16，记录至 epoch 30000）不符。功能无影响，若要写进论文需再核对。
