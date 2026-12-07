"""Shared inference for the pooled, month-aware direct policy."""
from functools import lru_cache
from math import tanh
from pathlib import Path

import numpy as np


def features(month, forecast, history):
    forecast = np.asarray(forecast, dtype=float).reshape(24)
    history = np.asarray(history, dtype=float)
    if history.shape != (24, 7):
        raise ValueError("Expected a 24 by 7 price history, newest day first.")
    profile = history.mean(axis=1)
    load_z = (forecast - forecast.mean()) / max(forecast.std(), 1e-8)
    price_z = (profile - profile.mean()) / max(profile.std(), 1e-8)
    angle = 2 * np.pi * np.arange(24) / 24
    sine, cosine = np.sin(angle), np.cos(angle)
    season = np.cos(2 * np.pi * (int(month) - 1) / 12)
    up, down = np.zeros(24), np.zeros(24)
    for hour in range(23):
        future = profile[hour + 1:hour + 5]
        up[hour] = (future.max() - profile[hour]) / 50.0
        down[hour] = (profile[hour] - future.min()) / 50.0
    direction = np.r_[np.sign(np.diff(history, axis=0)).mean(axis=1), 0.]
    ramp = np.r_[np.diff(load_z), 0.]
    return np.column_stack((np.ones(24), load_z, price_z, sine, cosine,
                            np.sin(2 * angle), np.cos(2 * angle), up, down,
                            direction, ramp, season * sine, season * cosine))


def actions(scores, energy_weight, initial_energy, eta):
    energy = float(np.clip(initial_energy, 0., 5.))
    result = np.empty(len(scores))
    for i, score in enumerate(scores):
        target = 2.5 * tanh(score + energy_weight * (2. * energy / 5. - 1.))
        lower = max(-2.5, -eta * energy)
        upper = min(2.5, (5. - energy) / eta)
        action = min(max(target, lower), upper)
        result[i] = action
        energy += eta * max(action, 0.) + min(action, 0.) / eta
    return result


@lru_cache(maxsize=2)
def weights(eta):
    name = "lossless" if eta == 1. else "lossy"
    with np.load(Path(__file__).with_name("direct_weights.npz"), allow_pickle=False) as f:
        theta = f[name]
    if theta.shape != (14,) or not np.isfinite(theta).all():
        raise ValueError("Invalid policy parameters")
    return theta


def schedule(month, initial_energy, net_load_forecast, past_realized_da_prices, eta):
    theta = weights(eta)
    scores = features(month, net_load_forecast, past_realized_da_prices) @ theta[:-1]
    return actions(scores, theta[-1], initial_energy, eta).reshape(24, 1)
