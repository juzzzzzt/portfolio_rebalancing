# Data routing
DATA_DIR = "data"
PRICES_FILE = "top3000_data_df.parquet"
DIVIDENDS_FILE = "top3000_dividends.parquet"
MARKET_CAPS_FILE = "top3000_market_caps.parquet"
PRESENCE_FILE = "top3000_presence_matrix.parquet"

# Backtest parameters
INITIAL_CAPITAL = 1_000_000
RISK_FREE_RATE = 0.07
TRADING_DAYS_PER_YEAR = 252

# Cov matrice windows
COV_WINDOWS = [126, 252, 504]

REBALANCE_FREQS = [21, 63, 126]

DEFAULT_COV_WINDOW = 252
DEFAULT_REBALANCE_FREQ = 21

N_ASSETS = 50
START_DATE = '2015-01-01'
END_DATE = '2024-12-31'

FIG_SIZE = (14, 8)
SAVE_FIGS = True
OUTPUT_DIR = "output"