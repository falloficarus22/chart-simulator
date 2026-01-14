import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import glob
import os
from sklearn.preprocessing import StandardScaler

class CryptoDataset(Dataset):
    def __init__(self, data_list, lookback=300, horizon=25):
        self.lookback = lookback
        self.horizon = horizon
        self.X, self.y = self._prepare_data(data_list)

    def _prepare_data(self, data_list):
        all_X = []
        all_y = []
        
        for df in data_list:
            # Features to normalize (Prices)
            price_cols = ['open', 'high', 'low', 'close']
            vol_col = 'volume'
            
            data = df[price_cols + [vol_col]].values
            
            # Sliding window
            for i in range(len(data) - self.lookback - self.horizon):
                window = data[i : i + self.lookback + self.horizon].copy()
                
                # Use the close price of the last input candle as the reference
                ref_price = window[self.lookback - 1, 3] # 3 is 'close'
                
                # 1. Scale Prices: log(price / ref_price)
                window[:, :4] = np.log(window[:, :4] / ref_price)
                
                # 2. Scale Volume: simple log transformation (log1p)
                window[:, 4] = np.log1p(window[:, 4])
                
                all_X.append(window[:self.lookback])
                all_y.append(window[self.lookback : self.lookback + self.horizon])
                
        return np.array(all_X, dtype=np.float32), np.array(all_y, dtype=np.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        # We flatten y for the model output layer
        return torch.from_numpy(self.X[idx]), torch.from_numpy(self.y[idx]).view(-1)

def load_processed_data(data_dir=None):
    if data_dir is None:
        # Try to find data directory relative to project root
        # Check current dir, then parent dir
        if os.path.exists("data/processed"):
            data_dir = "data/processed"
        elif os.path.exists("../data/processed"):
            data_dir = "../data/processed"
        else:
            raise FileNotFoundError("Could not find data/processed directory. Please ensure you are running from the project root or src directory.")
            
    files = glob.glob(f"{data_dir}/*_features.parquet")
    dfs = []
    for f in files:
        dfs.append(pd.read_parquet(f))
    return dfs

if __name__ == "__main__":
    # Test loading
    dfs = load_processed_data()
    # For testing, just use a subset (first symbol)
    dataset = CryptoDataset([dfs[0]], lookback=300, horizon=25)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    X_batch, y_batch = next(iter(dataloader))
    print(f"X shape: {X_batch.shape}") # (32, 300, 5)
    print(f"y shape: {y_batch.shape}") # (32, 125) -> 25 * 5
