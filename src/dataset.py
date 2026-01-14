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
            # Create a copy to avoid modifying original data
            data_df = df.copy()
            
            # 1. Log-transform Prices (OHLC)
            for col in ['open', 'high', 'low', 'close']:
                data_df[col] = np.log1p(data_df[col])
            
            # 2. Log-transform Volume (with small epsilon to avoid log(0))
            data_df['volume'] = np.log1p(data_df['volume'])
            
            features = ['open', 'high', 'low', 'close', 'volume']
            data = data_df[features].values
            
            # Sliding window
            for i in range(len(data) - self.lookback - self.horizon):
                # We can also normalize each window by its first element to make it stationary
                # But for now, simple log-transform handles the scale difference.
                all_X.append(data[i : i + self.lookback])
                all_y.append(data[i + self.lookback : i + self.lookback + self.horizon])
                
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
