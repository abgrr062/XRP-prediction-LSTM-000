import pandas as pd

def add_technical_indicators(data: pd.DataFrame) -> pd.DataFrame:
    """
    Adds technical indicators to the financial data.

    Args:
        data: A pandas DataFrame with at least 'High', 'Low', 'Close', and 'Volume' columns.

    Returns:
        A pandas DataFrame with the added technical indicators.
    """
    # Simple Moving Average (SMA)
    data['SMA_10'] = data['Close'].rolling(window=10).mean()
    data['SMA_30'] = data['Close'].rolling(window=30).mean()

    # Exponential Moving Average (EMA)
    data['EMA_10'] = data['Close'].ewm(span=10, adjust=False).mean()
    data['EMA_30'] = data['Close'].ewm(span=30, adjust=False).mean()

    # Relative Strength Index (RSI)
    delta = data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    data['RSI'] = 100 - (100 / (1 + rs))

    # Moving Average Convergence Divergence (MACD)
    ema_12 = data['Close'].ewm(span=12, adjust=False).mean()
    ema_26 = data['Close'].ewm(span=26, adjust=False).mean()
    data['MACD'] = ema_12 - ema_26
    data['MACD_signal'] = data['MACD'].ewm(span=9, adjust=False).mean()

    # Bollinger Bands
    data['BB_middle'] = data['Close'].rolling(window=20).mean()
    data['BB_std'] = data['Close'].rolling(window=20).std()
    data['BB_upper'] = data['BB_middle'] + (data['BB_std'] * 2)
    data['BB_lower'] = data['BB_middle'] - (data['BB_std'] * 2)

    # Clean up the data by dropping rows with NaN values
    data.dropna(inplace=True)

    return data

if __name__ == '__main__':
    # Example usage with the data fetching function from streams.py
    from apis.data.streams import get_ripple_data

    # Fetch the data
    ripple_data = get_ripple_data('2023-01-01')

    # Add technical indicators
    processed_data = add_technical_indicators(ripple_data)

    print(processed_data.head())
    print(f"\nData shape: {processed_data.shape}")
