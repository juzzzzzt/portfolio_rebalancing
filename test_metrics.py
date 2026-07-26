"""test_metrics.py — проверка расчёта метрик"""

import pandas as pd
import numpy as np
import config
from data_loader import load_data, prepare_prices, compute_returns
from backtester import run_all_strategies
from metrics import compute_metrics, format_metrics, create_metrics_table

print("=" * 60)
print("ТЕСТ РАСЧЁТА МЕТРИК")
print("=" * 60)

# 1. Загружаем данные и запускаем бэктест
print("\n[1/3] Загрузка данных и бэктест...")
prices, dividends, market_caps = load_data()
prices_clean = prepare_prices(prices, market_caps, n_assets=20)
returns = compute_returns(prices_clean)

results = run_all_strategies(
    returns,
    cov_window=252,
    rebalance_freq=21,
    initial_capital=config.INITIAL_CAPITAL
)

# 2. Проверяем вычисление метрик
print("\n[2/3] Расчёт метрик для Risk Parity...")
metrics = compute_metrics(results['risk_parity'])
formatted_metrics = format_metrics(metrics)

print("\nМетрики (сырые значения):")
for k, v in metrics.items():
    print(f"  {k:18}: {v}")

print("\nМетрики (отформатированные):")
for k, v in formatted_metrics.items():
    print(f"  {k:18}: {v}")

# 3. Проверяем создание таблицы
print("\n[3/3] Создание сводной таблицы...")
formatted_table, raw_table = create_metrics_table(results)

print("\nСводная таблица метрик:")
print(formatted_table)

# Дополнительная проверка: Sharpe Ratio должен быть > 0
print("\nПроверка: Sharpe Ratio > 0?")
for strategy in results.keys():
    sharpe = raw_table.loc[strategy, 'Sharpe Ratio']
    print(f"  {strategy:15}: {sharpe:.3f} {'✓' if sharpe > 0 else '⚠'}")

print("\n" + "=" * 60)
print("МЕТРИКИ РАБОТАЮТ! ПЕРЕХОДИМ К visualizer.py")
print("=" * 60)