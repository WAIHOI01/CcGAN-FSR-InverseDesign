import numpy as np
from pathlib import Path


PYCODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PYCODE_DIR.parent
SRC_DIR = PROJECT_ROOT / "FSR_dataset_0326"
OUT_DIR = PROJECT_ROOT / "FSR_dataset_0410"

KEYS_1_2 = [
    "R_ohm", "d", "d_c", "diff_r", "diff_sm", "diff_sq", "gap_2", "gap_sq",
    "l_res", "l_sq_sm", "p", "phi", "r", "r_c", "r_sq", "r_sq_sm", "s",
    "t_air", "t_copper", "t_sublayer", "t_sublayer_2", "t_sublayer_lossy",
    "theta", "w_sq", "w_sq_sm",
]
KEYS_3_4 = [
    "R_ohm", "d", "d_c", "diff_sm", "diff_sq", "gap_2", "gap_sq", "l_res",
    "l_sq_sm", "p", "phi", "r", "r_c", "r_sq", "r_sq_sm", "s", "t_air",
    "t_copper", "t_sublayer", "t_sublayer_2", "t_sublayer_lossy", "theta",
    "w_sq", "w_sq_sm",
]
TARGET_KEYS = KEYS_1_2.copy()
KEEP_KEYS = ["d", "diff_r", "gap_sq", "r_sq", "r_sq_sm", "t_sublayer", "w_sq_sm"]
PASS_THRESHOLD = 0.9
AR_THRESHOLD = 0.8


def load_npy(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return np.load(path, allow_pickle=True)


def validate_lengths(tag, s11, s21, param):
    if not (len(s11) == len(s21) == len(param)):
        raise ValueError(f"{tag} length mismatch: S11={len(s11)}, S21={len(s21)}, param={len(param)}")


def param_to_matrix(param_arr, expected_keys):
    if getattr(param_arr.dtype, "names", None) is not None:
        missing = [k for k in expected_keys if k not in param_arr.dtype.names]
        if missing:
            raise ValueError(f"Structured array missing fields: {missing}")
        return np.column_stack([param_arr[k].astype(np.float64) for k in expected_keys])

    arr = np.asarray(param_arr)
    if arr.ndim != 2:
        raise ValueError(f"Param array must be 2D, got shape={arr.shape}")
    if arr.shape[1] != len(expected_keys):
        raise ValueError(f"Expected {len(expected_keys)} param columns, got {arr.shape[1]}")
    return arr.astype(np.float64)


def align_param_array(param_arr, current_keys, target_keys, add_diff_r=False):
    mat = param_to_matrix(param_arr, current_keys)
    working_keys = list(current_keys)

    if add_diff_r and "diff_r" not in working_keys:
        key_to_idx = {k: i for i, k in enumerate(working_keys)}
        diff_r = mat[:, key_to_idx["r"]] - mat[:, key_to_idx["r_sq_sm"]]
        mat = np.column_stack([mat, diff_r])
        working_keys.append("diff_r")

    key_to_idx = {k: i for i, k in enumerate(working_keys)}
    return np.column_stack([mat[:, key_to_idx[k]] for k in target_keys])


def compute_ar(s11, s21):
    return 1.0 - np.abs(s11) ** 2 - np.abs(s21) ** 2


def find_widest_band(x, threshold):
    idx = np.where(x >= threshold)[0]
    if idx.size == 0:
        return None, np.array([-1, -1], dtype=np.int32)
    splits = np.split(idx, np.where(np.diff(idx) != 1)[0] + 1)
    widest = max(splits, key=len).astype(np.int32)
    return widest, np.array([widest[0], widest[-1]], dtype=np.int32)


def to_structured_array(matrix, keys):
    dtype = [(k, np.float32) for k in keys]
    out = np.zeros(matrix.shape[0], dtype=dtype)
    for i, k in enumerate(keys):
        out[k] = matrix[:, i].astype(np.float32)
    return out


def load_group(group_idx, key_spec, add_diff_r):
    s11 = load_npy(SRC_DIR / f"FSR_S11_{group_idx}.npy")
    s21 = load_npy(SRC_DIR / f"FSR_S21_{group_idx}.npy")
    param = load_npy(SRC_DIR / f"FSR_param_{group_idx}.npy")
    validate_lengths(f"set{group_idx}", s11, s21, param)
    aligned_param = align_param_array(param, key_spec, TARGET_KEYS, add_diff_r=add_diff_r)
    ar = compute_ar(s11, s21)
    return s11, s21, ar, aligned_param


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    s11_1, s21_1, ar_1, param_1 = load_group(1, KEYS_1_2, add_diff_r=False)
    s11_2, s21_2, ar_2, param_2 = load_group(2, KEYS_1_2, add_diff_r=False)
    s11_3, s21_3, ar_3, param_3 = load_group(3, KEYS_3_4, add_diff_r=True)
    s11_4, s21_4, ar_4, param_4 = load_group(4, KEYS_3_4, add_diff_r=True)

    data_s11 = np.concatenate([s11_1, s11_2, s11_3, s11_4], axis=0).astype(np.float32)
    data_s21 = np.concatenate([s21_1, s21_2, s21_3, s21_4], axis=0).astype(np.float32)
    data_ar = np.concatenate([ar_1, ar_2, ar_3, ar_4], axis=0).astype(np.float32)
    data_param = np.concatenate([param_1, param_2, param_3, param_4], axis=0).astype(np.float32)

    keep_col_idx = [TARGET_KEYS.index(k) for k in KEEP_KEYS]
    data_param_keep = data_param[:, keep_col_idx]
    data_param_struct = to_structured_array(data_param_keep, KEEP_KEYS)

    pass_ranges = []
    pass_indices = []
    abs_ranges = []
    abs_indices = []
    valid_pass = []
    valid_abs = []
    for s21_curve, ar_curve in zip(data_s21, data_ar):
        pass_idx, pass_range = find_widest_band(s21_curve, PASS_THRESHOLD)
        abs_idx, abs_range = find_widest_band(ar_curve, AR_THRESHOLD)
        pass_indices.append(pass_idx)
        abs_indices.append(abs_idx)
        pass_ranges.append(pass_range)
        abs_ranges.append(abs_range)
        valid_pass.append(pass_idx is not None)
        valid_abs.append(abs_idx is not None)

    label_array = np.column_stack([
        np.asarray(pass_ranges, dtype=np.int32),
        np.asarray(abs_ranges, dtype=np.int32),
    ]).astype(np.int32)

    np.save(OUT_DIR / "FSR_param_all.npy", data_param_struct)
    np.save(OUT_DIR / "FSR_S11_all.npy", data_s11)
    np.save(OUT_DIR / "FSR_S21_all.npy", data_s21)
    np.save(OUT_DIR / "FSR_AR_all.npy", data_ar)
    np.save(OUT_DIR / "FSR_label_all.npy", label_array)
    np.save(
        OUT_DIR / "FSR_label_extra.npy",
        {
            "passband_indices": np.array(pass_indices, dtype=object),
            "absorption_indices": np.array(abs_indices, dtype=object),
            "original_indices_kept": np.arange(data_s11.shape[0], dtype=np.int32),
            "freq_ghz": np.linspace(2.0, 16.0, data_s11.shape[1], dtype=np.float32),
            "valid_passband": np.asarray(valid_pass, dtype=bool),
            "valid_absorption": np.asarray(valid_abs, dtype=bool),
            "pass_threshold": PASS_THRESHOLD,
            "ar_threshold": AR_THRESHOLD,
            "is_filtered_dataset": False,
        },
        allow_pickle=True,
    )

    print("\n================ Full Dataset Build Done ================")
    print(f"Total samples kept: {data_s11.shape[0]}")
    print(f"Samples without passband >= {PASS_THRESHOLD}: {(~np.asarray(valid_pass)).sum()}")
    print(f"Samples without absorption >= {AR_THRESHOLD}: {(~np.asarray(valid_abs)).sum()}")
    print(f"Output directory: {OUT_DIR.resolve()}")
    print("Saved files:")
    print(OUT_DIR / "FSR_param_all.npy")
    print(OUT_DIR / "FSR_S11_all.npy")
    print(OUT_DIR / "FSR_S21_all.npy")
    print(OUT_DIR / "FSR_AR_all.npy")
    print(OUT_DIR / "FSR_label_all.npy")
    print(OUT_DIR / "FSR_label_extra.npy")


if __name__ == "__main__":
    main()
