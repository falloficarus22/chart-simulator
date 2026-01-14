import pandas as pd
import glob
import os
# import talib # Removed as not installed

# Note: If talib is not installed, we can use pandas_ta or manual calculations.
# Let's try to use basic pandas logic for the core ones to be safe, or install pandas_ta.

class FeatureEngineer:
    def __init__(self, input_dir="data/raw", output_dir="data/processed"):
        self.input_dir = input_dir
        self.output_dir = output_dir

    def add_technical_indicators(self, df):
        # SMA/EMA
        df['sma_20'] = df['close'].rolling(window=20).mean()
        df['sma_50'] = df['close'].rolling(window=50).mean()
        df['ema_20'] = df['close'].ewm(span=20, adjust=False).mean()
        
        # RSI (Simplified calculation)
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['rsi_14'] = 100 - (100 / (1 + rs))
        
        # ATR (Average True Range)
        high_low = df['high'] - df['low']
        high_close = (df['high'] - df['close'].shift()).abs()
        low_close = (df['low'] - df['close'].shift()).abs()
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = ranges.max(axis=1)
        df['atr_14'] = true_range.rolling(window=14).mean()
        
        # Returns
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = df['close'].apply(lambda x: pd.NA if x <=0 else x).pct_change() # Simple approach
        
        return df

    def process_all(self):
        files = glob.glob(f"{self.input_dir}/*_15m.parquet")
        for file in files:
            symbol = os.path.basename(file).split('_')[0]
            print(f"Engineering features for {symbol}...")
            df = pd.read_parquet(file)
            df = self.add_technical_indicators(df)
            
            # Drop NaN rows created by indicators
            df = df.dropna().reset_index(drop=True)
            
            output_path = f"{self.output_dir}/{symbol}_features.parquet"
            df.to_parquet(output_path, index=False)
            print(f"Saved processed data to {output_path}")

if __name__ == "__main__":
    # Add pandas_ta to requirements if needed, but for now using manual
    engineer = FeatureEngineer()
    engineer.process_all()
