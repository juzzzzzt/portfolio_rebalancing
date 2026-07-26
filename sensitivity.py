"""
sensitivity.py — анализ чувствительности результатов к параметрам.
Исследует влияние окна ковариационной матрицы и частоты ребалансировки.
"""

import pandas as pd
import numpy as np
import config
from backtester import run_backtest
from metrics import compute_metrics, format_metrics


def sensitivity_analysis(returns_df):
    """
    Полный анализ чувствительности:
    - Разные окна ковариационной матрицы (126, 252, 504 дня)
    - Разные частоты ребалансировки (21, 63, 126 дней)
    - Все три стратегии

    Args:
        returns_df: DataFrame дневных доходностей

    Returns:
        pd.DataFrame: сводная таблица результатов
    """
    strategies = ['equal_weight', 'min_variance', 'risk_parity']

    results = []

    print(f"\n{'=' * 70}")
    print(f"АНАЛИЗ ЧУВСТВИТЕЛЬНОСТИ")
    print(f"{'=' * 70}")
    print(f"Стратегии: {len(strategies)}")
    print(f"Окна ковариации: {config.COV_WINDOWS}")
    print(f"Частоты ребалансировки: {config.REBALANCE_FREQS}")
    print(f"Всего комбинаций: {len(strategies) * len(config.COV_WINDOWS) * len(config.REBALANCE_FREQS)}")
    print(f"{'=' * 70}\n")

    total_combinations = len(strategies) * len(config.COV_WINDOWS) * len(config.REBALANCE_FREQS)
    current = 0

    for strategy in strategies:
        for cov_window in config.COV_WINDOWS:
            for rebal_freq in config.REBALANCE_FREQS:
                current += 1
                print(f"[{current}/{total_combinations}] {strategy:15} | cov={cov_window:3}д | rebal={rebal_freq:3}д",
                      end=" ... ")

                try:
                    # Запуск бэктеста
                    bt = run_backtest(
                        returns_df,
                        cov_window=cov_window,
                        rebalance_freq=rebal_freq,
                        strategy=strategy,
                        initial_capital=config.INITIAL_CAPITAL,
                        trading_days=config.TRADING_DAYS_PER_YEAR
                    )

                    # Расчет метрик
                    metrics = compute_metrics(bt, config.RISK_FREE_RATE, config.TRADING_DAYS_PER_YEAR)

                    results.append({
                        'Strategy': strategy,
                        'Cov Window': cov_window,
                        'Rebal Freq (days)': rebal_freq,
                        'Annual Return': metrics['Annual Return'],
                        'Annual Volatility': metrics['Annual Volatility'],
                        'Sharpe Ratio': metrics['Sharpe Ratio'],
                        'Max Drawdown': metrics['Max Drawdown'],
                        'Total Return': metrics['Total Return']
                    })

                    print(f"✓ Sharpe={metrics['Sharpe Ratio']:.3f}")

                except Exception as e:
                    print(f"✗ Ошибка: {e}")

    # Создаем DataFrame
    results_df = pd.DataFrame(results)

    return results_df


def print_sensitivity_summary(sensitivity_df):
    """
    Выводит сводную таблицу анализа чувствительности.
    """
    print(f"\n{'=' * 100}")
    print("СВОДНАЯ ТАБЛИЦА АНАЛИЗА ЧУВСТВИТЕЛЬНОСТИ")
    print(f"{'=' * 100}\n")

    # Форматируем для вывода
    display_df = sensitivity_df.copy()
    display_df['Annual Return'] = display_df['Annual Return'].map(lambda x: f"{x:.2%}")
    display_df['Annual Volatility'] = display_df['Annual Volatility'].map(lambda x: f"{x:.2%}")
    display_df['Sharpe Ratio'] = display_df['Sharpe Ratio'].map(lambda x: f"{x:.3f}")
    display_df['Max Drawdown'] = display_df['Max Drawdown'].map(lambda x: f"{x:.2%}")
    display_df['Total Return'] = display_df['Total Return'].map(lambda x: f"{x:.2%}")

    print(display_df.to_string(index=False))

    print(f"\n{'=' * 100}\n")

    # Анализ по стратегиям
    print("СРЕДНИЕ МЕТРИКИ ПО СТРАТЕГИЯМ (усреднено по всем параметрам):")
    print("-" * 100)

    strategy_summary = sensitivity_df.groupby('Strategy').agg({
        'Annual Return': 'mean',
        'Annual Volatility': 'mean',
        'Sharpe Ratio': 'mean',
        'Max Drawdown': 'mean'
    })

    strategy_summary['Annual Return'] = strategy_summary['Annual Return'].map(lambda x: f"{x:.2%}")
    strategy_summary['Annual Volatility'] = strategy_summary['Annual Volatility'].map(lambda x: f"{x:.2%}")
    strategy_summary['Sharpe Ratio'] = strategy_summary['Sharpe Ratio'].map(lambda x: f"{x:.3f}")
    strategy_summary['Max Drawdown'] = strategy_summary['Max Drawdown'].map(lambda x: f"{x:.2%}")

    print(strategy_summary.to_string())

    return strategy_summary


def find_best_configuration(sensitivity_df, metric='Sharpe Ratio'):
    """
    Находит лучшую комбинацию параметров по заданной метрике.
    """
    best_idx = sensitivity_df[metric].idxmax()
    best_config = sensitivity_df.loc[best_idx]

    print(f"\nЛУЧШАЯ КОНФИГУРАЦИЯ по {metric}:")
    print(f"  Стратегия: {best_config['Strategy']}")
    print(f"  Окно ковариации: {best_config['Cov Window']} дней")
    print(f"  Частота ребалансировки: {best_config['Rebal Freq (days)']} дней")
    print(f"  {metric}: {best_config[metric]:.3f}")

    return best_config