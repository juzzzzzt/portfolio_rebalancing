"""
portfolios.py — стратегии формирования портфеля.
Три метода: Equal Weight, Min Variance, Risk Parity.
"""

import numpy as np
from scipy.optimize import minimize


def equal_weight(n_assets):
    """
    Равновзвешенный портфель.
    Все активы имеют одинаковый вес 1/N.
    """
    return np.ones(n_assets) / n_assets


def min_variance(cov_matrix):
    """
    Портфель минимальной дисперсии (Minimum Variance Portfolio).

    Задача оптимизации:
        min  w' * Σ * w
        при условиях:
            sum(w) = 1
            w >= 0  (без коротких позиций)

    Args:
        cov_matrix: ковариационная матрица доходностей (numpy array)

    Returns:
        weights: массив весов (numpy array)
    """
    n = cov_matrix.shape[0]

    # Начальное приближение — равные веса
    x0 = np.ones(n) / n

    # Ограничение: сумма весов = 1
    constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}]

    # Границы: каждый вес от 0 до 1 (без шортов)
    bounds = tuple((0.0, 1.0) for _ in range(n))

    # Целевая функция: дисперсия портфеля
    def portfolio_variance(w):
        return w @ cov_matrix @ w

    # Градиент (ускоряет оптимизацию)
    def portfolio_variance_grad(w):
        return 2 * cov_matrix @ w

    result = minimize(
        portfolio_variance,
        x0,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        jac=portfolio_variance_grad,
        options={'maxiter': 1000, 'ftol': 1e-12}
    )

    if not result.success:
        print(f"  ⚠ Min Variance: оптимизация не сошлась — {result.message}")
        # Возвращаем равные веса как fallback
        return equal_weight(n)

    weights = result.x

    # Нормализуем (на случай численных погрешностей)
    weights = np.clip(weights, 0, None)
    weights_sum = weights.sum()
    if weights_sum > 0:
        weights = weights / weights_sum

    return weights


def risk_parity(cov_matrix, max_iter=1000, tol=1e-10):
    """
    Risk Parity портфель.

    Идея: каждый актив вносит одинаковый вклад в общий риск портфеля.

    Вклад i-го актива в риск:
        RC_i = w_i * (Σ * w)_i / σ_p

    Целевая функция — минимизация отклонений вкладов от среднего:
        min  Σ (RC_i - σ_p/N)^2

    Args:
        cov_matrix: ковариационная матрица (numpy array)
        max_iter: максимальное число итераций
        tol: точность

    Returns:
        weights: массив весов (numpy array)
    """
    n = cov_matrix.shape[0]

    # Начальное приближение
    x0 = np.ones(n) / n

    # Ограничение: сумма весов = 1
    constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}]

    # Границы: небольшие положительные веса (избегаем деления на 0)
    bounds = tuple((1e-8, 1.0) for _ in range(n))

    def risk_parity_objective(w):
        # Волатильность портфеля
        port_var = w @ cov_matrix @ w
        port_vol = np.sqrt(port_var)

        if port_vol < 1e-12:
            return 0.0

        # Маржинальный вклад в риск
        marginal_risk = cov_matrix @ w

        # Абсолютный вклад в риск
        risk_contrib = w * marginal_risk / port_vol

        # Целевой вклад (равный для всех)
        target_risk = port_vol / n

        # Сумма квадратов отклонений
        return np.sum((risk_contrib - target_risk) ** 2)

    result = minimize(
        risk_parity_objective,
        x0,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': max_iter, 'ftol': tol}
    )

    if not result.success:
        print(f"   Risk Parity: оптимизация не сошлась — {result.message}")
        return equal_weight(n)

    weights = result.x

    # Нормализуем
    weights = np.clip(weights, 0, None)
    weights_sum = weights.sum()
    if weights_sum > 0:
        weights = weights / weights_sum

    return weights


def portfolio_volatility(weights, cov_matrix):
    """Годовая волатильность портфеля."""
    return np.sqrt(weights @ cov_matrix @ weights)


def risk_contributions(weights, cov_matrix):
    """
    Возвращает вклад каждого актива в риск портфеля.
    Сумма всех вкладов = волатильность портфеля.
    """
    port_vol = portfolio_volatility(weights, cov_matrix)
    if port_vol < 1e-12:
        return np.zeros_like(weights)

    marginal = cov_matrix @ weights
    return weights * marginal / port_vol


def get_weights(strategy, cov_matrix, n_assets):
    """
    Универсальная функция получения весов по названию стратегии.

    Args:
        strategy: 'equal_weight', 'min_variance', 'risk_parity'
        cov_matrix: ковариационная матрица
        n_assets: количество активов

    Returns:
        weights: numpy array
    """
    if strategy == 'equal_weight':
        return equal_weight(n_assets)
    elif strategy == 'min_variance':
        return min_variance(cov_matrix)
    elif strategy == 'risk_parity':
        return risk_parity(cov_matrix)
    else:
        raise ValueError(f"Неизвестная стратегия: {strategy}")