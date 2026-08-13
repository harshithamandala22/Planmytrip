"""Generate a fresh next-trading-day prediction from the saved model.

Example: python predict.py --ticker HONAUT.NS
"""
import argparse
from src.predict import predict_next_day


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict the next trading-day close")
    parser.add_argument("--ticker", default="HONAUT.NS")
    args = parser.parse_args()
    result = predict_next_day(args.ticker)
    symbol = "₹" if args.ticker.upper().endswith(".NS") else "$"
    print(f"{result['ticker']} next-day forecast: {symbol}{result['forecast']:,.2f}")
    print(f"Latest completed close ({result['as_of'].date()}): {symbol}{result['last_close']:,.2f}")
    print(f"Change: {result['change']:+.2f} ({result['change_pct']:+.2f}%)")
    print(f"Model: {result['model']} | historical RMSE: {symbol}{result['historical_rmse']:,.2f}")
