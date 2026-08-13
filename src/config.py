"""Central project settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

DEFAULT_TICKER = "HONAUT.NS"
DEFAULT_START = "2018-01-01"
DEFAULT_END = None
TEST_FRACTION = 0.20
RANDOM_STATE = 42
LSTM_WINDOW = 30
LSTM_EPOCHS = 60
LSTM_PATIENCE = 8
ARIMA_P_RANGE = range(0, 6)
ARIMA_D_RANGE = range(0, 3)
ARIMA_Q_RANGE = range(0, 6)

for directory in (DATA_DIR, MODEL_DIR, REPORT_DIR):
    directory.mkdir(exist_ok=True)
