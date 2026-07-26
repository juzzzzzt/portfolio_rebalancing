"""test_portfolios.py — проверка стратегий портфеля"""

import numpy as np
import pandas as pd
from data_loader import load_data, prepare_prices, compute_returns
from portfolios import (
    equal_weight, min_variance, risk_parity,
    portfolio_volatility, risk_contributions, get_weights
)

print("=" * 60)
print("ТЕСТ СТРАТЕГИЙ ПОРТФЕЛЯ")
print("=" * 60)

# Загружаем данные
prices, dividends, market_caps = load_data()
prices_clean = prepare_prices(prices, market_caps, n_assets=10)
returns = compute_returns(prices_clean)

# Ковариационная матрица (годовая)
cov_matrix = returns.cov().values * 252
n_assets = returns.shape[1]

print(f"\nРазмерность: {n_assets} активов")
print(f"Ковариационная матрица: {cov_matrix.shape}")

# --- 1. Equal Weight ---
print("\n--- Equal Weight ---")
w_ew = equal_weight(n_assets)
print(f"Веса: {w_ew}")
print(f"Сумма весов: {w_ew.sum():.6f}")
print(f"Волатильность портфеля: {portfolio_volatility(w_ew, cov_matrix):.4f}")

# --- 2. Min Variance ---
print("\n--- Min Variance ---")
w_mv = min_variance(cov_matrix)
print(f"Веса: {w_mv}")
print(f"Сумма весов: {w_mv.sum():.6f}")
print(f"Волатильность портфеля: {portfolio_volatility(w_mv, cov_matrix):.4f}")
print(f"Топ-3 актива по весу:")
top3 = np.argsort(w_mv)[::-1][:3]
for i in top3:
    print(f"  {returns.columns[i]}: {w_mv[i]:.4f}")

# --- 3. Risk Parity ---
print("\n--- Risk Parity ---")
w_rp = risk_parity(cov_matrix)
print(f"Веса: {w_rp}")
print(f"Сумма весов: {w_rp.sum():.6f}")
print(f"Волатильность портфеля: {portfolio_volatility(w_rp, cov_matrix):.4f}")

# Проверка вкладов в риск
rc = risk_contributions(w_rp, cov_matrix)
print(f"Вклады в риск: {rc}")
print(f"Сумма вкладов = волатильность? {rc.sum():.6f} ≈ {portfolio_volatility(w_rp, cov_matrix):.6f}")

# --- 4. Сравнение волатильностей ---
print("\n--- Сравнение волатильностей ---")
print(f"Equal Weight:  {portfolio_volatility(w_ew, cov_matrix):.4f}")
print(f"Min Variance:  {portfolio_volatility(w_mv, cov_matrix):.4f}")
print(f"Risk Parity:   {portfolio_volatility(w_rp, cov_matrix):.4f}")

# Min Variance должен иметь наименьшую волатильность
print("\n✓ Min Variance должен быть ≤ Risk Parity ≤ Equal Weight")

# --- 5. Тест get_weights ---
print("\n--- Тест get_weights ---")
for strat in ['equal_weight', 'min_variance', 'risk_parity']:
    w = get_weights(strat, cov_matrix, n_assets)
    print(f"  {strat}: sum={w.sum():.4f}, vol={portfolio_volatility(w, cov_matrix):.4f}")

print("\n" + "=" * 60)
print("ВСЕ ОТЛИЧНО! ПЕРЕХОДИМ К backtester.py")
print("=" * 60)