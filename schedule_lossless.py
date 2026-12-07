from direct_runtime import schedule


def schedule_lossless(month, day, weekday, initial_energy, days_remaining,
                      net_load_forecast, past_net_load_forecasts, past_realized_net_load,
                      past_realized_da_prices):
    return schedule(month, initial_energy, net_load_forecast, past_realized_da_prices, 1.0)
