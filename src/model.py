import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class TimeSeriesTransformer(nn.Module):
    def __init__(self, input_dim, d_model, nhead, num_layers, dim_feedforward, output_dim, max_len=500):
        super(TimeSeriesTransformer, self).__init__()
        
        self.embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len)
        
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.1,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)
        
        # Prediction head: flattened output to match prediction horizon * features
        self.decoder = nn.Linear(d_model, output_dim)

    def forward(self, src):
        # src shape: (batch_size, seq_len, input_dim)
        x = self.embedding(src)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        
        # We take the last sequence output or pooling
        # For sequence-to-sequence style prediction, we can use the latent of the last token
        # or use all tokens and proj. Here we take last token for simplicity in mapping to horizon
        x = x[:, -1, :] 
        
        out = self.decoder(x)
        return out

def get_model(input_dim, prediction_horizon=25, feature_count=5):
    # output_dim = prediction_horizon * 5 (OHLCV)
    output_dim = prediction_horizon * feature_count
    return TimeSeriesTransformer(
        input_dim=input_dim,
        d_model=128,
        nhead=8,
        num_layers=4,
        dim_feedforward=512,
        output_dim=output_dim,
        max_len=1000
    )
