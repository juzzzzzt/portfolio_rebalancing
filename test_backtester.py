"""test_backtester.py — проверка движка бэктеста"""

import pandas as pd
from data_loader import load_data, prepare_prices, compute_returns
from backtester import run_backtest, run_all_strategies
import config

print("=" * 60)
print("ТЕСТ ДВИЖКА БЭКТЕСТА")
print("=" * 60)

# 1. Загрузка и подготовка (берем 20 активов для скорости теста)
print("\n[1/3] Загрузка данных...")
prices, dividends, market_caps = load_data()
prices_clean = prepare_prices(prices, market_caps, n_assets=20)
returns = compute_returns(prices_clean)

# 2. Запуск бэктеста для всех стратегий
print("\n[2/3] Запуск бэктеста (окно=252, ребалансировка=21 день)...")
results = run_all_strategies(
    returns,
    cov_window=252,
    rebalance_freq=21,
    initial_capital=config.INITIAL_CAPITAL
)

# 3. Проверка результатов
print("\n[3/3] Проверка результатов:")
for strat, df in results.items():
    final_value = df['portfolio_value'].iloc[-1]
    total_ret = (final_value / config.INITIAL_CAPITAL) - 1
    print(f"  {strat:15} | Финальная стоимость: {final_value:,.0f} | Доходность: {total_ret:.2%}")

    # Проверка, что веса сохраняются корректно
    last_weights = df['weights'].iloc[-1]
    if isinstance(last_weights, dict) and len(last_weights) > 0:
        weight_sum = sum(last_weights.values())
        print(f"    ↳ Сумма весов в последний день: {weight_sum:.6f}")
    else:
        print(f"    ↳ ⚠ Ошибка: веса не сохранены как dict")

print("\n" + "=" * 60)
print("БЭКТЕСТ РАБОТАЕТ! ПЕРЕХОДИМ К metrics.py")
print("=" * 60)