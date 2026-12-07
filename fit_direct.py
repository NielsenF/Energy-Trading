"""Offline refit using all released days. Never imported by a scheduler."""
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import differential_evolution
from direct_data import released_days
from direct_runtime import actions, features


def fit(days, eta):
    matrix = np.array([features(calendar[0], fc, hist) for calendar, fc, _, _, hist, _ in days])
    prices = np.array([row[-1] for row in days]).ravel()
    def objective(theta):
        scores = (matrix @ theta[:-1]).ravel()
        exchanges = actions(scores, theta[-1], 5., eta)
        return float(prices @ exchanges) / len(days)
    initial = np.zeros(14)
    initial[[1, 2, 13]] = [-1., -.5, -.5]
    result = differential_evolution(objective, [(-3., 3.)] * 13 + [(-3., 0.)],
                                    rng=np.random.default_rng(42), x0=initial, polish=False,
                                    popsize=6, maxiter=100, tol=.01)
    print(f"eta={eta} generations={result.nit} objective={result.fun:.8f}", flush=True)
    return result.x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    days = list(released_days(args.data_dir))
    np.savez(args.output, lossless=fit(days, 1.), lossy=fit(days, .95))
