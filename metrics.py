"""
metrics.py — расчёт ключевых метрик эффективности портфелей.
Содержит функции для вычисления: доходность, волатильность, Шарп, просадка.
"""

import numpy as np
import pandas as pd
import config


def compute_metrics(backtest_df, risk_free_rate=config.RISK_FREE_RATE, trading_days=config.TRADING_DAYS_PER_YEAR):
    """
    Вычисляет основные метрики эффективности портфеля.

    Args:
        backtest_df: DataFrame результатов бэктеста (с колонками portfolio_value, daily_return)
        risk_free_rate: безрисковая ставка (годовая)
        trading_days: количество торговых дней в году

    Returns:
        dict: словарь с метриками
    """
    values = backtest_df['portfolio_value'].values
    daily_returns = backtest_df['daily_return'].values[1:]  # пропускаем первый 0

    # Общее количество дней
    n_days = len(values)
    n_years = n_days / trading_days

    # 1. Общая доходность
    total_return = (values[-1] / values[0]) - 1

    # 2. Годовая доходность (CAGR)
    annual_return = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else 0

    # 3. Волатильность (годовая)
    annual_volatility = np.std(daily_returns) * np.sqrt(trading_days) if len(daily_returns) > 1 else 0

    # 4. Коэффициент Шарпа (безрисковая ставка учитывается)
    sharpe_ratio = (annual_return - risk_free_rate) / annual_volatility if annual_volatility > 0 else 0

    # 5. Максимальная просадка
    cumulative_max = np.maximum.accumulate(values)
    drawdown = (values - cumulative_max) / cumulative_max
    max_drawdown = np.min(drawdown)

    # 6. Период (лет)
    period_years = n_years

    return {
        'Total Return': total_return,
        'Annual Return': annual_return,
        'Annual Volatility': annual_volatility,
        'Sharpe Ratio': sharpe_ratio,
        'Max Drawdown': max_drawdown,
        'Period (years)': period_years,
        'Number of Days': n_days
    }


def format_metrics(metrics_dict):
    """
    Форматирует метрики для вывода в красивом виде.
    """
    return {
        'Total Return': f"{metrics_dict['Total Return']:.2%}",
        'Annual Return': f"{metrics_dict['Annual Return']:.2%}",
        'Annual Volatility': f"{metrics_dict['Annual Volatility']:.2%}",
        'Sharpe Ratio': f"{metrics_dict['Sharpe Ratio']:.3f}",
        'Max Drawdown': f"{metrics_dict['Max Drawdown']:.2%}",
        'Period (years)': f"{metrics_dict['Period (years)']:.1f}"
    }


def compute_drawdown_series(backtest_df):
    """
    Возвращает серию просадок для визуализации.

    Args:
        backtest_df: DataFrame результатов бэктеста

    Returns:
        pd.Series: просадки (отрицательные значения)
    """
    values = backtest_df['portfolio_value'].values
    cumulative_max = np.maximum.accumulate(values)
    drawdown = (values - cumulative_max) / cumulative_max
    return pd.Series(drawdown, index=backtest_df.index)


def compute_cumulative_returns(backtest_df):
    """
    Возвращает кумулятивную доходность портфеля.

    Args:
        backtest_df: DataFrame результатов бэктеста

    Returns:
        pd.Series: кумулятивная доходность
    """
    return backtest_df['portfolio_value'] / backtest_df['portfolio_value'].iloc[0] - 1


def create_metrics_table(results_dict):
    """
    Создает сводную таблицу метрик для всех стратегий.

    Args:
        results_dict: словарь {название_стратегии: backtest_df}

    Returns:
        pd.DataFrame: таблица метрик
    """
    metrics = []

    for strategy_name, df in results_dict.items():
        metrics_dict = compute_metrics(df)
        metrics_dict['Strategy'] = strategy_name
        metrics.append(metrics_dict)

    # Конвертируем в DataFrame и форматируем
    metrics_df = pd.DataFrame(metrics).set_index('Strategy')

    # Форматируем для вывода
    formatted = metrics_df.apply(lambda x: x.map(
        lambda val: f"{val:.2%}" if isinstance(val, float) and 'Return' in x.name else val
    ), axis=1)

    # Отдельно форматируем Sharpe Ratio
    formatted['Sharpe Ratio'] = metrics_df['Sharpe Ratio'].map(lambda x: f"{x:.3f}")

    return formatted, metrics_df


def compute_benchmark_metrics(portfolio_returns, benchmark_returns):
    """
    Метрики относительно бенчмарка (S&P 500).
    """
    # Приводим к общим датам
    common = portfolio_returns.index.intersection(benchmark_returns.index)
    port = portfolio_returns.loc[common]
    bench = benchmark_returns.loc[common]

    # Excess returns (превышение над бенчмарком)
    excess = port - bench

    # Annualized excess return (Alpha грубый)
    annual_excess = excess.mean() * 252

    # Tracking Error (волатильность отклонения от бенчмарка)
    tracking_error = excess.std() * np.sqrt(252)

    # Information Ratio = Alpha / Tracking Error
    info_ratio = annual_excess / tracking_error if tracking_error > 0 else 0

    # Beta (чувствительность к рынку)
    covariance = np.cov(port.values, bench.values)[0, 1]
    benchmark_variance = np.var(bench.values)
    beta = covariance / benchmark_variance if benchmark_variance > 0 else 1

    # Jensen's Alpha (альфа по CAPM)
    port_annual = port.mean() * 252
    bench_annual = bench.mean() * 252
    alpha = port_annual - (0.07 + beta * (bench_annual - 0.07))  # Rf = 7%

    return {
        'Annual Excess Return': annual_excess,
        'Tracking Error': tracking_error,
        'Information Ratio': info_ratio,
        'Beta': beta,
        'Alpha (Jensen)': alpha
    }