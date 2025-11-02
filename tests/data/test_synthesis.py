import pytest
import pandas as pd
from apis.data.synthesis import add_technical_indicators

def test_add_technical_indicators():
    # Create a sample dataframe
    data = pd.DataFrame({
        'High': [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 210, 220, 230, 240, 250, 260, 270, 280, 290, 300],
        'Low': [5, 15, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115, 125, 135, 145, 155, 165, 175, 185, 195, 205, 215, 225, 235, 245, 255, 265, 275, 285, 295],
        'Close': [8, 18, 28, 38, 48, 58, 68, 78, 88, 98, 108, 118, 128, 138, 148, 158, 168, 178, 188, 198, 208, 218, 228, 238, 248, 258, 268, 278, 288, 298],
        'Volume': [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000, 2100, 2200, 2300, 2400, 2500, 2600, 2700, 2800, 2900, 3000]
    })

    # Add technical indicators
    processed_data = add_technical_indicators(data)

    # Check that the new columns have been added
    assert 'SMA_10' in processed_data.columns
    assert 'SMA_30' in processed_data.columns
    assert 'EMA_10' in processed_data.columns
    assert 'EMA_30' in processed_data.columns
    assert 'RSI' in processed_data.columns
    assert 'MACD' in processed_data.columns
    assert 'MACD_signal' in processed_data.columns
    assert 'BB_middle' in processed_data.columns
    assert 'BB_std' in processed_data.columns
    assert 'BB_upper' in processed_data.columns
    assert 'BB_lower' in processed_data.columns
