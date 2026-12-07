"""Offline replay and fitting inputs, from the two released CSVs."""
import csv
import numpy as np


def released_days(folder):
    def read(name):
        with (folder / name).open(newline="") as f:
            return list(csv.DictReader(f))
    initial = read("initial_history.csv")
    rows = initial + read("training_data.csv")
    if len(initial) != 168 or len(rows) % 24:
        raise ValueError("Expected seven history days and complete trading days")
    def column(key):
        return np.array([float(r[key]) for r in rows]).reshape(-1, 24)
    price = column("da_price_usd_per_mwh")
    forecasts = column("da_net_load_forecast_mw")
    load = column("realized_net_load_mw")
    for i in range(7, len(price)):
        row = rows[i * 24]
        calendar = tuple(int(row[k]) for k in ("month", "day_of_month", "day_of_week"))
        def past(array):
            return array[i-7:i][::-1].T.copy()
        yield calendar, forecasts[i].reshape(24, 1), past(forecasts), past(load), past(price), price[i]
