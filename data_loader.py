"""
data_loader.py — загрузка и подготовка данных.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import config

# Колонки, которые являются макро-факторами или индексами, а не отдельными акциями
EXCLUDE_COLS = [
    'mkt-rf', 'spx-rf', 'spx_fut', 'acc_rate', 'rf', 'mkt',
    'smb', 'hml', 'rmw', 'cma', 'mom', 'umd'
]


def load_data():
    """Загружает все parquet файлы."""
    data_dir = Path(config.DATA_DIR)
    print(f"  Загрузка из: {data_dir}")

    prices = pd.read_parquet(data_dir / config.PRICES_FILE)
    dividends = pd.read_parquet(data_dir / config.DIVIDENDS_FILE)
    market_caps = pd.read_parquet(data_dir / config.MARKET_CAPS_FILE)

    # Presence матрицу пока не используем, фильтруем по market caps и ценам

    print(f"  ✓ Prices:      {prices.shape}")
    print(f"  ✓ Dividends:   {dividends.shape}")
    print(f"  ✓ Market caps: {market_caps.shape}")

    return prices, dividends, market_caps


def prepare_prices(prices_df, market_caps_df, n_assets=50, start_date=None, end_date=None):
    """
    Подготавливает матрицу цен:
    1. Удаляет макро-факторы.
    2. Выбирает топ-N активов по средней рыночной капитализации.
    3. Заполняет пропуски (ffill) и удаляет строки с полными NaN.
    """
    # --- 1. Индекс в datetime ---
    if not isinstance(prices_df.index, pd.DatetimeIndex):
        prices_df.index = pd.to_datetime(prices_df.index)

    # --- 2. Фильтр по датам ---
    if start_date:
        prices_df = prices_df[prices_df.index >= start_date]
    if end_date:
        prices_df = prices_df[prices_df.index <= end_date]

    # --- 3. Удаляем макро-колонки, если они есть ---
    cols_to_drop = [col for col in EXCLUDE_COLS if col in prices_df.columns]
    if cols_to_drop:
        prices_df = prices_df.drop(columns=cols_to_drop)
        print(f"  ✓ Исключены макро-колонки: {cols_to_drop}")

    # --- 4. Выбор топ-N активов по рыночной капитализации ---
    # Берем среднюю капитализацию за последний доступный год (или весь период, если данных мало)
    # Сначала приведем market_caps к тем же датам и колонкам
    common_cols = list(set(prices_df.columns) & set(market_caps_df.columns))
    mc_aligned = market_caps_df[common_cols].reindex(index=prices_df.index)

    # Считаем среднюю капитализацию по каждой акции (игнорируя NaN)
    avg_mc = mc_aligned.mean(skipna=True)

    # Сортируем и берем топ-N
    top_tickers = avg_mc.nlargest(n_assets).index.tolist()

    # Фильтруем цены только по этим тикерам
    prices_clean = prices_df[top_tickers].copy()

    # --- 5. Очистка пропусков ---
    # Forward fill для пропущенных торговых дней
    prices_clean = prices_clean.ffill()
    # Удаляем строки в начале, где еще не было данных (все NaN)
    prices_clean = prices_clean.dropna(how='all')
    # Удаляем колонки (акции), которые все еще полностью состоят из NaN
    prices_clean = prices_clean.dropna(axis=1, how='all')

    print(f"\n  ✓ Итого: {prices_clean.shape[0]} торговых дней × {prices_clean.shape[1]} активов")
    print(f"  ✓ Период: {prices_clean.index[0].date()} — {prices_clean.index[-1].date()}")
    print(f"  ✓ Топ-5 тикеров по капитализации: {prices_clean.columns.tolist()[:5]}")

    return prices_clean


def compute_returns(prices_df):
    """Считает дневные доходности (простые)."""
    returns = prices_df.pct_change().dropna()
    print(f"  ✓ Доходности: {returns.shape}")
    return returns


def compute_total_returns(prices_df, dividends_df=None):
    """Доходность с учётом дивидендов (total return)."""
    returns = prices_df.pct_change()

    if dividends_df is not None:
        if not isinstance(dividends_df.index, pd.DatetimeIndex):
            dividends_df.index = pd.to_datetime(dividends_df.index)

        # Выравниваем по общим тикерам и датам
        common_cols = list(set(prices_df.columns) & set(dividends_df.columns))
        if common_cols:
            div_aligned = dividends_df[common_cols].reindex(
                index=prices_df.index, columns=common_cols, fill_value=0
            )
            # Дивидендная доходность = дивиденд / цену
            div_yield = div_aligned / prices_df[common_cols]
            # Заменяем NaN в дивидендах на 0 перед сложением
            div_yield = div_yield.fillna(0)
            returns[common_cols] = returns[common_cols].add(div_yield, fill_value=0)
            print(f"  ✓ Учтены дивиденды для {len(common_cols)} активов")

    return returns.dropna()


def load_sp500_benchmark(start_date=None, end_date=None):
    """
    Загружает данные S&P 500 через yfinance.

    Returns:
        pd.Series: дневные доходности S&P 500
    """
    import yfinance as yf

    print("  Загрузка S&P 500 через yfinance...")

    # Загружаем данные S&P 500
    sp500 = yf.download('^GSPC', start=start_date, end=end_date, auto_adjust=True)

    if sp500.empty:
        print("  ⚠ Не удалось загрузить S&P 500, используем синтетический бенчмарк")
        return None

    # Извлекаем цены закрытия
    sp500_prices = sp500['Close'].squeeze()

    # Считаем доходности
    sp500_returns = sp500_prices.pct_change().dropna()

    print(f"  ✓ S&P 500: {len(sp500_returns)} дней")
    print(f"  Период: {sp500_returns.index[0].date()} — {sp500_returns.index[-1].date()}")

    return sp500_returns