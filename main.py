"""
main.py — главный файл запуска проекта.

Тема: Сравнительный анализ стратегий ребалансировки портфеля
      и чувствительность мер риска

Задачи:
1. Сформировать три портфеля: равновзвешенный, минимальный риск, risk parity
2. Реализовать бэктест с ежемесячной ребалансировкой (rolling window 252 дня)
3. Рассчитать показатели эффективности
4. Исследовать чувствительность к параметрам
5. Построить кривые капитала и диаграммы просадок
"""

import pandas as pd
import numpy as np
from pathlib import Path
import config

from data_loader import load_data, prepare_prices, compute_returns
from backtester import run_backtest, run_all_strategies
from metrics import compute_metrics, format_metrics, create_metrics_table, compute_drawdown_series, compute_benchmark_metrics
from sensitivity import sensitivity_analysis, print_sensitivity_summary, find_best_configuration
from visualizer import plot_all, plot_sensitivity_heatmap


def main():
    """Главная функция запуска проекта."""

    print("=" * 80)
    print("  СРАВНИТЕЛЬНЫЙ АНАЛИЗ СТРАТЕГИЙ РЕБАЛАНСИРОВКИ ПОРТФЕЛЯ")
    print("  и чувствительность мер риска")
    print("=" * 80)

    # Создаем папку для результатов
    Path(config.OUTPUT_DIR).mkdir(exist_ok=True)

    # =================================================================
    # ШАГ 1: Загрузка и подготовка данных
    # =================================================================
    print("\n[ШАГ 1/5] Загрузка и подготовка данных...")
    print("-" * 80)

    prices, dividends, market_caps = load_data()

    prices_clean = prepare_prices(
        prices,
        market_caps,
        n_assets=config.N_ASSETS,
        start_date=config.START_DATE,
        end_date=config.END_DATE
    )

    returns = compute_returns(prices_clean)

    print(f"\n  Параметры бэктеста:")
    print(f"    • Период: {config.START_DATE or 'начало данных'} — {config.END_DATE or 'конец данных'}")
    print(f"    • Количество активов: {config.N_ASSETS}")
    print(f"    • Начальный капитал: {config.INITIAL_CAPITAL:,}")
    print(f"    • Безрисковая ставка: {config.RISK_FREE_RATE:.1%}")

    # =================================================================
    # ШАГ 2: Бэктест трех стратегий
    # =================================================================
    print("\n[ШАГ 2/5] Запуск бэктеста трех стратегий...")
    print("-" * 80)

    backtest_results = run_all_strategies(
        returns,
        cov_window=config.DEFAULT_COV_WINDOW,
        rebalance_freq=config.DEFAULT_REBALANCE_FREQ,
        initial_capital=config.INITIAL_CAPITAL
    )

    # =================================================================
    # ШАГ 3: Расчет метрик эффективности
    # =================================================================
    print("\n[ШАГ 3/5] Расчет показателей эффективности...")
    print("-" * 80)

    formatted_table, raw_table = create_metrics_table(backtest_results)

    print("\nСВОДНАЯ ТАБЛИЦА МЕТРИК:")
    print(formatted_table.to_string())

    # Сохраняем таблицу
    metrics_file = Path(config.OUTPUT_DIR) / 'metrics_summary.csv'
    raw_table.to_csv(metrics_file)
    print(f"\n  ✓ Таблица сохранена: {metrics_file}")

    # =================================================================
    # ШАГ 4: Анализ чувствительности
    # =================================================================
    print("\n[ШАГ 4/5] Анализ чувствительности к параметрам...")
    print("-" * 80)

    sensitivity_df = sensitivity_analysis(returns)

    # Вывод сводной таблицы
    print_sensitivity_summary(sensitivity_df)

    # Поиск лучшей конфигурации
    best_config = find_best_configuration(sensitivity_df, metric='Sharpe Ratio')

    # Сохраняем результаты анализа чувствительности
    sensitivity_file = Path(config.OUTPUT_DIR) / 'sensitivity_analysis.csv'
    sensitivity_df.to_csv(sensitivity_file, index=False)
    print(f"\n  ✓ Таблица чувствительности сохранена: {sensitivity_file}")

    # =================================================================
    # ШАГ 5: Визуализация
    # =================================================================
    print("\n[ШАГ 5/5] Построение графиков...")
    print("-" * 80)

    # Загружаем бенчмарк S&P 500
    from data_loader import load_sp500_benchmark
    benchmark_returns = load_sp500_benchmark(
        start_date=config.START_DATE,
        end_date=config.END_DATE
    )

    # Основные графики с бенчмарком
    from visualizer import plot_equity_curves, plot_drawdowns, plot_weights_heatmap, plot_sensitivity_heatmap

    plot_equity_curves(backtest_results, benchmark_returns=benchmark_returns, save=config.SAVE_FIGS)
    plot_drawdowns(backtest_results, save=config.SAVE_FIGS)

    # Тепловые карты весов для каждой стратегии
    for strategy_name, df in backtest_results.items():
        plot_weights_heatmap(df, strategy_name=strategy_name, save=config.SAVE_FIGS)

    # График чувствительности
    plot_sensitivity_heatmap(sensitivity_df, metric='Sharpe Ratio', save=config.SAVE_FIGS)

    # =================================================================
    # ИТОГ
    # =================================================================
    print("\n" + "=" * 80)
    print("  ПРОЕКТ ЗАВЕРШЕН!")
    print("=" * 80)
    print(f"\n  Результаты сохранены в папке: {config.OUTPUT_DIR}/")
    print(f"    • metrics_summary.csv — метрики эффективности")
    print(f"    • sensitivity_analysis.csv — анализ чувствительности")
    print(f"    • equity_curves.png — кривые капитала")
    print(f"    • drawdowns.png — диаграммы просадок")
    print(f"    • weights_*.png — тепловые карты весов")
    print(f"    • sensitivity.png — тепловая карта чувствительности")
    print("\n" + "=" * 80)

    # Метрики относительно S&P 500
    if benchmark_returns is not None:
        print("\nМЕТРИКИ ОТНОСИТЕЛЬНО S&P 500:")
        print("-" * 80)
        for strategy_name, df in backtest_results.items():
            port_returns = df['daily_return']
            bm = compute_benchmark_metrics(port_returns, benchmark_returns)
            print(f"\n  {strategy_name}:")
            print(f"    Alpha (Jensen):    {bm['Alpha (Jensen)']:.2%}")
            print(f"    Beta:              {bm['Beta']:.3f}")
            print(f"    Tracking Error:    {bm['Tracking Error']:.2%}")
            print(f"    Information Ratio: {bm['Information Ratio']:.3f}")

if __name__ == '__main__':
    main()