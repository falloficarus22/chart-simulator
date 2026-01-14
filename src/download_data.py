import os
import pandas as pd
from pybit.unified_trading import HTTP
from datetime import datetime, timedelta
import time
from tqdm import tqdm
import argparse

class BybitDownloader:
    def __init__(self, api_key=None, api_secret=None):
        # Bybit public API doesn't strictly need keys for klines, but good to have
        self.session = HTTP(
            testnet=False,
            api_key=api_key,
            api_secret=api_secret,
        )
        self.interval = "15"  # 15 minutes
        self.limit = 1000     # Bybit max limit per request

    def fetch_klines(self, symbol, start_time, end_time):
        """
        Fetch klines for a specific interval.
        start_time and end_time are milliseconds timestamps.
        """
        klines = []
        current_start = start_time
        
        while current_start < end_time:
            try:
                response = self.session.get_kline(
                    category="linear",
                    symbol=symbol,
                    interval=self.interval,
                    start=current_start,
                    end=end_time,
                    limit=self.limit
                )
                
                if response['retCode'] == 0:
                    data = response['result']['list']
                    if not data:
                        break
                    
                    klines.extend(data)
                    
                    # Bybit returns data sorted by start time descending (newest first)
                    # The last item in the list is the oldest one in the batch
                    oldest_in_batch = int(data[-1][0])
                    
                    # Move current_start is tricky because Bybit returns desc. 
                    # If we get 1000, we need to fetch the next 1000 BEFORE the oldest in batch
                    # Actually, usually it's easier to paginate backwards from end_time.
                    
                    # Update end_time for next request to be just before the oldest candle we got
                    end_time = oldest_in_batch - 1
                else:
                    print(f"Error fetching {symbol}: {response['retMsg']}")
                    break
                    
            except Exception as e:
                print(f"Exception: {e}")
                time.sleep(1)
                continue
                
        return klines

    def process_to_df(self, klines):
        if not klines:
            return pd.DataFrame()
            
        columns = ['timestamp', 'open', 'high', 'low', 'close', 'volume', 'turnover']
        df = pd.DataFrame(klines, columns=columns)
        
        # Convert to float
        for col in ['open', 'high', 'low', 'close', 'volume', 'turnover']:
            df[col] = df[col].astype(float)
            
        # Convert timestamp to datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'].astype(int), unit='ms')
        
        # Sort by timestamp ascending
        df = df.sort_values('timestamp').reset_index(drop=True)
        return df

    def download_history(self, symbol, years=8):
        print(f"Downloading {symbol} for the last {years} years...")
        
        end_dt = datetime.utcnow()
        start_dt = end_dt - timedelta(days=years*365)
        
        start_ts = int(start_dt.timestamp() * 1000)
        end_ts = int(end_dt.timestamp() * 1000)
        
        raw_klines = self.fetch_klines(symbol, start_ts, end_ts)
        df = self.process_to_df(raw_klines)
        
        if not df.empty:
            output_path = f"data/raw/{symbol}_15m.parquet"
            df.to_parquet(output_path, index=False)
            print(f"Saved {len(df)} candles to {output_path}")
        else:
            print(f"No data found for {symbol}")

if __name__ == "__main__":
    symbols = ["BTCUSDT", "ETHUSDT", "XRPUSDT", "SUIUSDT", "ADAUSDT", "XLMUSDT", "DOGEUSDT", "HBARUSDT"]
    downloader = BybitDownloader()
    
    for symbol in symbols:
        downloader.download_history(symbol, years=8)
