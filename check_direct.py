"""Replay the public data with the exact Gradescope function signatures."""
import argparse
from importlib import import_module
from pathlib import Path
from time import perf_counter
import numpy as np
from direct_data import released_days


def replay(model, days):
    name = "schedule_" + model
    scheduler = getattr(import_module(name), name)
    eta = 1. if model == "lossless" else .95
    energy, revenue = 5., 0.
    tolerance = 1e-7
    start = perf_counter()
    for i, (calendar, forecast, old_fc, old_load, old_prices, actual) in enumerate(days):
        actions = scheduler(*calendar, energy, len(days) - i - 1, forecast, old_fc, old_load, old_prices)
        if actions.shape != (24, 1) or not np.isfinite(actions).all():
            raise ValueError(f"{model} day {i}: invalid output")
        p = actions[:, 0]
        states = energy + np.cumsum(eta * np.maximum(p, 0.) + np.minimum(p, 0.) / eta)
        if np.max(np.abs(p)) > 2.5 + tolerance or states.min() < -tolerance or states.max() > 5. + tolerance:
            raise ValueError(f"{model} day {i}: infeasible action or energy")
        energy = float(states[-1])
        revenue -= float(actual @ p)
    print(f"{model}: {len(days)} days passed, revenue = ${revenue:,.2f}, replay = {perf_counter()-start:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, type=Path)
    args = parser.parse_args()
    days = list(released_days(args.data_dir))
    for model in ("lossless", "lossy"):
        replay(model, days)
