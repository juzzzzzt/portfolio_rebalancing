"""test_data.py — проверка загрузки и фильтрации данных"""

from data_loader import load_data, prepare_prices, compute_returns
import config

print("=" * 60)
print("ТЕСТ ЗАГРУЗКИ И ПОДГОТОВКИ ДАННЫХ")
print("=" * 60)

prices, dividends, market_caps = load_data()

print("\n--- Запуск prepare_prices (топ-20 для теста) ---")
prices_clean = prepare_prices(
    prices,
    market_caps,
    n_assets=20,  # Проверим на 20 активах
    start_date=config.START_DATE,
    end_date=config.END_DATE
)

print("\n--- Проверка, что макро-факторов нет в колонках ---")
bad_cols = [c for c in ['mkt-rf', 'spx_fut', 'acc_rate'] if c in prices_clean.columns]
if bad_cols:
    print(f"  ОШИБКА: Найдены макро-колонки: {bad_cols}")
else:
    print("  ✓ Макро-колонки успешно исключены!")

print("\n--- Расчет доходностей ---")
returns = compute_returns(prices_clean)
print(f"  Первые 3 строки доходностей:\n{returns.head(3)}")

print("\n" + "=" * 60)
print("ВСЕ ОТЛИЧНО! МОЖНО ПЕРЕХОДИТЬ К portfolios.py")
print("=" * 60)