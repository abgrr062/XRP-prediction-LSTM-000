import yfinance as yf
import pandas as pd

def get_ripple_data(start_date: str = '2020-01-01', end_date: str = None) -> pd.DataFrame:
    """
    Fetches historical Ripple (XRP) data from Yahoo Finance.

    Args:
        start_date: The start date for the data in 'YYYY-MM-DD' format.
        end_date: The end date for the data in 'YYYY-MM-DD' format. If None, fetches up to the current date.

    Returns:
        A pandas DataFrame containing the historical data.
    """
    ticker = yf.Ticker("XRP-USD")
    data = ticker.history(start=start_date, end=end_date, interval="1d")
    return data

if __name__ == '__main__':
    # Example usage
    ripple_data = get_ripple_data('2023-01-01')
    print(ripple_data.head())
    print(f"\nData shape: {ripple_data.shape}")
