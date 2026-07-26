"""test_visualizer.py — проверка визуализации"""

import config
from data_loader import load_data, prepare_prices, compute_returns
from backtester import run_all_strategies
from metrics import create_metrics_table
from visualizer import plot_all

print("=" * 60)
print("ТЕСТ ВИЗУАЛИЗАЦИИ")
print("=" * 60)

# 1. Загрузка и бэктест
print("\n[1/2] Загрузка данных и бэктест...")
prices, dividends, market_caps = load_data()
prices_clean = prepare_prices(prices, market_caps, n_assets=config.N_ASSETS)
returns = compute_returns(prices_clean)

results = run_all_strategies(
    returns,
    cov_window=config.DEFAULT_COV_WINDOW,
    rebalance_freq=config.DEFAULT_REBALANCE_FREQ,
    initial_capital=config.INITIAL_CAPITAL
)

# 2. Метрики
print("\n[2/2] Расчёт метрик...")
formatted_table, _ = create_metrics_table(results)
print("\n" + formatted_table.to_string())

# 3. Визуализация
plot_all(results, save=config.SAVE_FIGS)

print("\n" + "=" * 60)
print("ВИЗУАЛИЗАЦИЯ ГОТОВА! ПЕРЕХОДИМ К main.py")
print("=" * 60)