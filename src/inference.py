import torch
import pandas as pd
import numpy as np
import os
import glob
from model import get_model
import matplotlib.pyplot as plt

def run_inference(symbol="BTC", lookback=300, horizon=25):
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load the model
    # Note: input_dim=5 (OHLCV), feature_count=5 (OHLCV)
    model = get_model(input_dim=5, prediction_horizon=horizon, feature_count=5).to(device)
    
    # Path handling
    model_path = os.path.join("models", "transformer_v1.pth")
    if not os.path.exists(model_path):
        model_path = os.path.join("..", "models", "transformer_v1.pth")
    
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"Model loaded from {model_path}")

    # 2. Get latest data
    data_dir = "data/processed"
    if not os.path.exists(data_dir):
        data_dir = "../data/processed"
    
    # Try direct match or prefix match (e.g., BTC -> BTCUSDT)
    files = glob.glob(os.path.join(data_dir, f"{symbol}_features.parquet"))
    if not files:
        files = glob.glob(os.path.join(data_dir, f"{symbol}*_features.parquet"))
    
    if not files:
        print(f"Error: No processed data found for {symbol} in {data_dir}")
        print(f"Available files: {[os.path.basename(f) for f in glob.glob(os.path.join(data_dir, '*_features.parquet'))]}")
        return
    
    # Sort files to get the best match (e.g. shortest name or exact match first)
    files.sort(key=len)
    target_file = files[0]
    print(f"Using data from: {target_file}")
    
    df = pd.read_parquet(target_file)
    
    # Get last 'lookback' candles
    if len(df) < lookback:
        print(f"Error: Data for {symbol} is too short ({len(df)} < {lookback})")
        return
    
    # We only need OHLCV columns for the current model architecture
    features = ['open', 'high', 'low', 'close', 'volume']
    recent_data = df[features].tail(lookback).copy()
    
    # 3. Preprocess (Window-Relative Log-transform)
    # Using the last close as a reference point
    ref_price = recent_data['close'].iloc[-1]
    
    # Prices: log(price / ref_price)
    recent_data[['open', 'high', 'low', 'close']] = np.log(recent_data[['open', 'high', 'low', 'close']] / ref_price)
    # Volume: log1p
    recent_data['volume'] = np.log1p(recent_data['volume'])
    
    # Convert to tensor
    input_tensor = torch.from_numpy(recent_data.values.astype(np.float32)).unsqueeze(0).to(device)
    
    # 4. Inference
    with torch.no_grad():
        output = model(input_tensor)
        # Reshape output from (1, horizon * 5) back to (horizon, 5)
        predictions = output.view(horizon, 5).cpu().numpy()
    
    # 5. Inverse Transformation
    # Predictions are [log(o/ref), log(h/ref), log(l/ref), log(c/ref), log1p(v)]
    # We turn log(x/ref) -> exp(log(x/ref)) * ref -> (x/ref) * ref -> x
    predictions_transformed = predictions.copy()
    predictions_transformed[:, :4] = np.exp(predictions_transformed[:, :4]) * ref_price
    predictions_transformed[:, 4] = np.expm1(predictions_transformed[:, 4])
    
    # Create a DataFrame for predictions
    pred_df = pd.DataFrame(predictions_transformed, columns=features)
    
    print(f"\nPredicted next {horizon} candles for {symbol}:")
    print(pred_df.head())
    
    # 6. Visualization using Candlesticks
    try:
        import mplfinance as mpf
        plot_candlesticks(df[features].tail(50), pred_df, symbol)
    except Exception as e:
        print(f"Could not plot candlesticks: {e}")
        print("Falling back to simple plot...")
        plot_results(df[features].tail(100), pred_df, symbol)

def post_process_candles(df):
    """Ensure logical consistency: High >= Open/Close >= Low"""
    df['high'] = df[['open', 'close', 'high']].max(axis=1)
    df['low'] = df[['open', 'close', 'low']].min(axis=1)
    return df

def plot_candlesticks(history, predictions, symbol):
    import mplfinance as mpf
    
    # Prepare history
    history = history.copy()
    history.columns = [c.capitalize() for c in history.columns]
    
    # Prepare predictions
    predictions = predictions.copy()
    predictions = post_process_candles(predictions)
    predictions.columns = [c.capitalize() for c in predictions.columns]
    
    # Create combined dataframe for plotting
    # We append predictions to history but mark them
    history['Type'] = 'Historical'
    predictions['Type'] = 'Predicted'
    
    # Create the plot
    full_df = pd.concat([history, predictions])
    # mpf expects a DatetimeIndex, let's create a dummy one if needed
    full_df.index = pd.date_range(start='2024-01-01', periods=len(full_df), freq='15min')
    
    # Style configuration
    mc = mpf.make_marketcolors(up='g', down='r', inherit=True)
    s  = mpf.make_mpf_style(marketcolors=mc, gridstyle=':', y_on_right=True)
    
    # Define vertical line to separate history and prediction
    # Use the timestamp index for vlines
    split_time = full_df.index[len(history)-1]
    
    save_path = f"{symbol}_candlestick.png"
    mpf.plot(full_df, type='candle', style=s, title=f"\n{symbol} Forecast (Candlestick Pattern)",
             ylabel='Price', volume=True, vlines=dict(vlines=split_time, linewidths=2, colors='blue', alpha=0.5),
             savefig=save_path, figratio=(12, 7))
    
    print(f"Candlestick visualization saved to {save_path}")

def plot_results(history, predictions, symbol):
    plt.figure(figsize=(12, 6))
    # ... (rest of the existing fallback plot remains similar or could be removed if mpf works)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", type=str, default="BTC", help="Symbol to predict (e.g. BTC, ETH)")
    args = parser.parse_args()
    
    run_inference(symbol=args.symbol)
