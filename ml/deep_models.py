"""Independent small DL classifiers for binary next-session direction."""
import math
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from time import perf_counter

from .model_factory import DL_NAMES

class RecurrentClassifier(nn.Module):
    def __init__(self, name, features, hidden=32):
        super().__init__()
        cls = nn.LSTM if name == "lstm" else nn.GRU
        self.rnn = cls(features, hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(hidden, 1))

    def forward(self, x):
        output, _ = self.rnn(x)
        return self.head(output[:, -1, :]).squeeze(-1)

class CausalConv(nn.Module):
    def __init__(self, in_channels, out_channels, dilation):
        super().__init__()
        self.left = 2*dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=3, dilation=dilation)

    def forward(self, x):
        return self.conv(nn.functional.pad(x, (self.left, 0)))

class TCNBlock(nn.Module):
    def __init__(self, input_channels, channels, dilation):
        super().__init__()
        self.net = nn.Sequential(
            CausalConv(input_channels, channels, dilation), nn.ReLU(), nn.Dropout(0.2),
            CausalConv(channels, channels, dilation), nn.ReLU(), nn.Dropout(0.2))
        self.skip = nn.Conv1d(input_channels, channels, 1) if input_channels != channels else nn.Identity()
        self.out = nn.ReLU()

    def forward(self, x):
        return self.out(self.net(x) + self.skip(x))

class TCNClassifier(nn.Module):
    def __init__(self, features, channels=32):
        super().__init__()
        self.blocks = nn.Sequential(TCNBlock(features, channels, 1),
                                    TCNBlock(channels, channels, 2),
                                    TCNBlock(channels, channels, 4))
        self.head = nn.Linear(channels, 1)

    def forward(self, x):
        return self.head(self.blocks(x.transpose(1, 2))[:, :, -1]).squeeze(-1)

class TransformerClassifier(nn.Module):
    """Lightweight encoder for an entirely observed historical sequence."""
    def __init__(self, features, width=32, heads=4):
        super().__init__()
        if width % 2 or width % heads:
            raise ValueError("width must be even and divisible by heads")
        self.width = width
        self.project = nn.Linear(features, width)
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=64,
            dropout=0.2, activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=1, norm=nn.LayerNorm(width),
            enable_nested_tensor=False
        )
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(width, 1))

    def forward(self, x):
        x = self.project(x)
        # Sinusoidal time-order encoding; supports arbitrary window lengths.
        positions = torch.arange(x.shape[1], device=x.device, dtype=x.dtype).unsqueeze(1)
        frequencies = torch.exp(
            torch.arange(0, self.width, 2, device=x.device, dtype=x.dtype)
            * (-math.log(10000.0) / self.width)
        )
        angles = positions * frequencies
        encoding = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2)
        # No future row is present in this window. All tokens are available
        # at the decision cutoff; only the last encoded token is classified.
        encoded = self.encoder(x + encoding.unsqueeze(0))
        return self.head(encoded[:, -1, :]).squeeze(-1)

def create_deep_model(name, features):
    if name in ("lstm", "gru"):
        return RecurrentClassifier(name, features)
    if name == "tcn":
        return TCNClassifier(features)
    if name == "transformer":
        return TransformerClassifier(features)
    raise ValueError(f"Invalid DL model: {name}")

def predict_deep(name, X, y, latest, epochs=15, batch_size=64, device="auto", seed=42):
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive.")
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("Invalid device.")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                       else "cpu" if device == "auto" else device)
    if X.ndim != 3 or latest.shape != (1, *X.shape[1:]) or y.shape != (len(X),):
        raise ValueError("Invalid sequence shape.")
    if not np.isfinite(X).all() or not np.isfinite(latest).all() or set(np.unique(y)) != {0, 1}:
        raise ValueError("Invalid data or labels.")
    start = perf_counter()
    # Fit scaler using training windows only; repeated observations are weighted
    # by how often they occur in these windows. Latest window never fitted.
    scaler = StandardScaler()
    n, steps, features = X.shape
    scaled = scaler.fit_transform(X.reshape(-1, features)).reshape(n, steps, features)
    last = scaler.transform(latest.reshape(-1, features)).reshape(1, steps, features)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.from_numpy(scaled.astype(np.float32)),
                                     torch.from_numpy(y.astype(np.float32))),
                        batch_size=batch_size, shuffle=True, generator=gen, num_workers=0)
    model = create_deep_model(name, features).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for epoch in range(epochs):
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb.to(dev)), yb.to(dev))
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"{name}: non-finite training loss at epoch {epoch+1}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    with torch.inference_mode():
        p = float(torch.sigmoid(model(torch.from_numpy(last.astype(np.float32)).to(dev))).item())
    if not np.isfinite(p) or not 0 <= p <= 1:
        raise RuntimeError("Invalid model probability.")
    if dev.type == "cuda":
        torch.cuda.synchronize()
    predicted = int(p >= 0.5)
    return dict(model=name, direction="上漲" if predicted else "非上漲",
                up_probability=p*100, non_up_probability=(1-p)*100,
                confidence=(p if predicted else 1-p)*100,
                elapsed_seconds=perf_counter()-start, device=str(dev),
                epochs=epochs)
