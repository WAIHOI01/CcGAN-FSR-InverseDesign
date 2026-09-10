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
    dequantize_curve,
    pack_slice,
    quantize_curve,
    unpack_header,
)

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT_DIR = os.path.join(DEMO_DIR, "data")
RECOMMENDED_PER_SLICE = 3
DEFAULT_CHUNK = 256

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
