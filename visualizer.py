"""
visualizer.py — визуализация результатов бэктеста.
Создает графики: equity curves, drawdowns, heatmaps.
"""

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path
import config
from metrics import compute_drawdown_series


def setup_plot_style():
    """Настраивает стиль графиков."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['figure.figsize'] = config.FIG_SIZE
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.grid'] = True
    plt.rcParams['grid.alpha'] = 0.3


def plot_equity_curves(backtest_results, benchmark_returns=None, title='Equity Curves', save=True):
    """
    График кривых капитала для всех стратегий + бенчмарк S&P 500.

    Args:
        backtest_results: dict {strategy_name: DataFrame}
        benchmark_returns: pd.Series дневных доходностей бенчмарка (S&P 500)
        title: заголовок графика
        save: сохранять ли в файл
    """
    setup_plot_style()

    fig, ax = plt.subplots(figsize=config.FIG_SIZE)

    colors = {
        'equal_weight': 'blue',
        'min_variance': 'red',
        'risk_parity': 'green',
        'S&P 500': 'black'
    }

    # Строим кривые стратегий
    for strategy_name, df in backtest_results.items():
        normalized = df['portfolio_value'] / df['portfolio_value'].iloc[0]
        ax.plot(df.index, normalized,
                label=strategy_name,
                color=colors.get(strategy_name, 'purple'),
                linewidth=1.5,
                alpha=0.8)

    # Строим кривую бенчмарка S&P 500
    if benchmark_returns is not None:
        # Вычисляем кумулятивную доходность
        cumulative_sp500 = (1 + benchmark_returns).cumprod()

        # Нормализуем к начальной стоимости = 1
        # Приводим к тому же индексу что и портфели
        if len(backtest_results) > 0:
            first_strategy = list(backtest_results.values())[0]
            # Берем только даты, которые есть в бэктесте
            common_dates = benchmark_returns.index.intersection(first_strategy.index)
            sp500_aligned = cumulative_sp500.loc[common_dates]

            # Нормализуем к 1 в начальную дату
            sp500_normalized = sp500_aligned / sp500_aligned.iloc[0]

            ax.plot(sp500_normalized.index, sp500_normalized.values,
                    label='S&P 500',
                    color=colors['S&P 500'],
                    linewidth=2,
                    linestyle='--',
                    alpha=0.7)

    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Normalized Portfolio Value', fontsize=12)
    ax.legend(loc='upper left', fontsize=10)

    # Форматируем ось Y как проценты от начального капитала
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.0%}'))

    if save:
        Path(config.OUTPUT_DIR).mkdir(exist_ok=True)
        plt.savefig(Path(config.OUTPUT_DIR) / 'equity_curves.png', dpi=150, bbox_inches='tight')
        print(f"  ✓ График сохранен: {config.OUTPUT_DIR}/equity_curves.png")

    plt.tight_layout()
    plt.show()


def plot_drawdowns(backtest_results, title='Drawdowns', save=True):
    """
    График просадок для всех стратегий.

    Args:
        backtest_results: dict {strategy_name: DataFrame}
        title: заголовок графика
        save: сохранять ли в файл
    """
    setup_plot_style()

    fig, ax = plt.subplots(figsize=config.FIG_SIZE)

    colors = {
        'equal_weight': 'blue',
        'min_variance': 'red',
        'risk_parity': 'green'
    }

    for strategy_name, df in backtest_results.items():
        drawdown = compute_drawdown_series(df)
        ax.fill_between(df.index, drawdown, 0,
                        label=strategy_name,
                        color=colors.get(strategy_name, 'black'),
                        alpha=0.4)

    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Drawdown', fontsize=12)
    ax.legend(loc='lower left', fontsize=10)

    # Форматируем ось Y как проценты
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.0%}'))

    if save:
        Path(config.OUTPUT_DIR).mkdir(exist_ok=True)
        plt.savefig(Path(config.OUTPUT_DIR) / 'drawdowns.png', dpi=150, bbox_inches='tight')
        print(f"  ✓ График сохранен: {config.OUTPUT_DIR}/drawdowns.png")

    plt.tight_layout()
    plt.show()


def plot_weights_heatmap(backtest_df, strategy_name='Portfolio', save=True):
    """
    Тепловая карта весов активов во времени.

    Args:
        backtest_df: DataFrame результатов бэктеста (с колонкой weights)
        strategy_name: название стратегии
        save: сохранять ли в файл
    """
    setup_plot_style()

    # Извлекаем веса из словарей
    weights_list = backtest_df['weights'].tolist()

    # Пропускаем пустые словари (начало бэктеста)
    weights_list = [w for w in weights_list if isinstance(w, dict) and len(w) > 0]

    if not weights_list:
        print("  ⚠ Нет данных о весах для визуализации")
        return

    # Создаем DataFrame весов
    weights_df = pd.DataFrame(weights_list)
    weights_df.index = backtest_df.index[-len(weights_df):]

    # Берем только топ-10 активов по среднему весу
    top_assets = weights_df.mean().nlargest(10).index.tolist()
    weights_top = weights_df[top_assets]

    # Создаем тепловую карту
    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(weights_top.T, aspect='auto', cmap='viridis',
                   interpolation='nearest')

    ax.set_yticks(range(len(top_assets)))
    ax.set_yticklabels(top_assets, fontsize=9)
    ax.set_xlabel('Time', fontsize=12)
    ax.set_title(f'Portfolio Weights — {strategy_name}', fontsize=14, fontweight='bold')

    # Цветовая шкала
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Weight', fontsize=10)

    if save:
        Path(config.OUTPUT_DIR).mkdir(exist_ok=True)
        plt.savefig(Path(config.OUTPUT_DIR) / f'weights_{strategy_name}.png',
                    dpi=150, bbox_inches='tight')
        print(f"  ✓ График сохранен: {config.OUTPUT_DIR}/weights_{strategy_name}.png")

    plt.tight_layout()
    plt.show()


def plot_sensitivity_heatmap(sensitivity_df, metric='Sharpe Ratio', save=True):
    """
    Тепловая карта чувствительности к параметрам.

    Args:
        sensitivity_df: DataFrame с результатами анализа чувствительности
        metric: метрика для визуализации
        save: сохранять ли в файл
    """
    setup_plot_style()

    # Парсим метрику из строки в число
    if metric in sensitivity_df.columns:
        df = sensitivity_df.copy()
        # Преобразуем строки типа "0.523" или "52.3%" в float
        df[metric] = pd.to_numeric(df[metric].astype(str).str.replace('%', ''), errors='coerce')

        # Создаем pivot table
        pivot = df.pivot_table(
            values=metric,
            index='Strategy',
            columns='Cov Window',
            aggfunc='mean'
        )

        fig, ax = plt.subplots(figsize=(10, 6))
        im = ax.imshow(pivot.values, cmap='RdYlGn', aspect='auto', vmin=0, vmax=2)

        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, fontsize=10)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index, fontsize=10)
        ax.set_title(f'Sensitivity: {metric} by Covariance Window',
                     fontsize=14, fontweight='bold')
        ax.set_xlabel('Covariance Window (days)', fontsize=12)
        ax.set_ylabel('Strategy', fontsize=12)

        # Добавляем значения на ячейки
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                val = pivot.values[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                            color='black', fontsize=9)

        plt.colorbar(im, ax=ax, label=metric)

        if save:
            Path(config.OUTPUT_DIR).mkdir(exist_ok=True)
            plt.savefig(Path(config.OUTPUT_DIR) / 'sensitivity.png',
                        dpi=150, bbox_inches='tight')
            print(f"  ✓ График сохранен: {config.OUTPUT_DIR}/sensitivity.png")

        plt.tight_layout()
        plt.show()
    else:
        print(f"  ⚠ Метрика '{metric}' не найдена в DataFrame")


def plot_all(backtest_results, save=True):
    """
    Создает все основные графики.

    Args:
        backtest_results: dict {strategy_name: DataFrame}
        save: сохранять ли в файл
    """
    print("\n[Визуализация]")
    plot_equity_curves(backtest_results, save=save)
    plot_drawdowns(backtest_results, save=save)

    # Тепловые карты весов для каждой стратегии
    for strategy_name, df in backtest_results.items():
        plot_weights_heatmap(df, strategy_name=strategy_name, save=save)