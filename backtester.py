
import numpy as np
import pandas as pd
from portfolios import get_weights


def run_backtest(
        returns_df,
        cov_window=252,
        rebalance_freq=21,
        strategy='equal_weight',
        initial_capital=1_000_000,
        trading_days=252
):
    """
    Запуск бэктеста одной стратегии.

    Args:
        returns_df: DataFrame дневных доходностей [дата × тикер]
        cov_window: окно для расчета ковариационной матрицы (дни)
        rebalance_freq: частота ребалансировки (дни)
        strategy: 'equal_weight', 'min_variance', 'risk_parity'
        initial_capital: начальный капитал
        trading_days: количество торговых дней в году (для годовой ковариации)

    Returns:
        result_df: DataFrame с историей стоимости портфеля, дневных доходностей и весов
    """
    dates = returns_df.index
    n_days = len(dates)
    n_assets = returns_df.shape[1]
    tickers = returns_df.columns.tolist()

    # Массивы для хранения истории
    portfolio_values = np.zeros(n_days)
    daily_returns = np.zeros(n_days)

    # Для хранения весов (чтобы потом анализировать)
    # Будем сохранять строку с весами через запятую или как объект
    weights_history = []

    # Инициализация
    portfolio_values[0] = initial_capital
    daily_returns[0] = 0.0

    # Начальные веса (равные, пока не накопится окно)
    current_weights = np.ones(n_assets) / n_assets

    print(f"  Запуск бэктеста: {strategy} | окно={cov_window}д | ребалансировка={rebalance_freq}д")

    for i in range(1, n_days):
        # 1. Проверка на ребалансировку
        if i % rebalance_freq == 0:
            # Берем исторические данные за последние cov_window дней
            start_idx = max(0, i - cov_window)
            hist_returns = returns_df.iloc[start_idx:i + 1]

            # Если данных достаточно для оценки ковариации (минимум 30 дней)
            if len(hist_returns) >= 30:
                # Годовая ковариационная матрица
                cov_matrix = hist_returns.cov().values * trading_days

                # Получаем новые оптимальные веса
                current_weights = get_weights(strategy, cov_matrix, n_assets)

                # Защита от NaN/Inf в весах (fallback на равные веса)
                if not np.all(np.isfinite(current_weights)):
                    current_weights = np.ones(n_assets) / n_assets

        # 2. Применение доходности текущего дня
        # Доходность портфеля = сумма(вес_актива * доходность_актива)
        day_return = np.dot(current_weights, returns_df.iloc[i].values)

        # Если day_return NaN (например, все активы дали NaN), считаем 0
        if np.isnan(day_return):
            day_return = 0.0

        daily_returns[i] = day_return
        portfolio_values[i] = portfolio_values[i - 1] * (1 + day_return)

        # Сохраняем веса (как словарь для удобства чтения в DataFrame)
        weights_history.append(dict(zip(tickers, current_weights)))

    # 3. Сборка результирующего DataFrame
    # Вставляем пустой словарь для 0-го дня, чтобы длины совпадали
    weights_history = [{}] + weights_history

    result_df = pd.DataFrame({
        'portfolio_value': portfolio_values,
        'daily_return': daily_returns,
        'weights': weights_history
    }, index=dates)

    return result_df


def run_all_strategies(returns_df, cov_window=252, rebalance_freq=21, initial_capital=1_000_000):
    """
    Запускает бэктест для всех трех стратегий с одинаковыми параметрами.
    """
    strategies = ['equal_weight', 'min_variance', 'risk_parity']
    results = {}

    for strat in strategies:
        print(f"\n[{strat.upper()}]")
        results[strat] = run_backtest(
            returns_df,
            cov_window=cov_window,
            rebalance_freq=rebalance_freq,
            strategy=strat,
            initial_capital=initial_capital
        )

    return results