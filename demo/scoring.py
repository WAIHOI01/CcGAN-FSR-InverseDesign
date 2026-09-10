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
