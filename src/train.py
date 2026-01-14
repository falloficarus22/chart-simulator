import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from dataset import CryptoDataset, load_processed_data
from model import get_model
import os

def train():
    # settings
    lookback = 300
    horizon = 25
    batch_size = 64
    epochs = 20  # Increased for better convergence
    lr = 1e-4
    
    # Load all processed data
    print("Loading data...")
    dfs = load_processed_data()
    
    # For initial training, we might want to sample or use a subset if data is too large
    dataset = CryptoDataset(dfs, lookback=lookback, horizon=horizon)
    
    # Using more data for better patterns
    subset_fraction = 0.5 
    if subset_fraction < 1.0:
        subset_size = int(len(dataset) * subset_fraction)
        print(f"Subsampling to {subset_size} samples ({subset_fraction*100}%)...")
        dataset, _ = random_split(dataset, [subset_size, len(dataset) - subset_size])
    
    train_size = int(0.9 * len(dataset)) # More for training
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print("NOTE: We are using window-relative normalization to fix price continuity.")
    
    model = get_model(input_dim=5, prediction_horizon=horizon, feature_count=5).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            
            optimizer.zero_grad()
            output = model(X)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                output = model(X)
                val_loss += criterion(output, y).item()
        
        avg_val_loss = val_loss/len(val_loader)
        print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss/len(train_loader):.6f}, Val Loss: {avg_val_loss:.6f}")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_dir = "models" if os.path.exists("src") else "../models"
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, "transformer_v1.pth")
            torch.save(model.state_dict(), save_path)
            print(f"--> Saved best model to {save_path}")

if __name__ == "__main__":
    train()
