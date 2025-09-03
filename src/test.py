import json

import torch
import torch.nn as nn
from gnn_timeseries_model import TimeSeriesGNN

# ---------- minimal usage example (synthetic) ----------
if __name__ == "__main__":
    with open("settings.json", "r") as f:
        settings = json.load(f)

    B, T, F = 4, 64, 16  # batch, timesteps, features
    num_classes = 3  # e.g. for classification

    x = torch.randn(B, T, F)
    y = torch.randn(B, num_classes)

    model = TimeSeriesGNN(
        loss_function=nn.CrossEntropyLoss(),
        timesteps=T,
        num_features=F,
        hidden_dim=settings["model"]["hidden_dim"],
        gnn_layers=settings["model"]["gnn_layers"],
        conv_type=settings["model"]["conv_type"],
        heads=settings["model"]["heads"],
        k=settings["model"]["k"],
        edge_attr_dim=settings["model"]["edge_attr_dim"],
        out_dim=num_classes,
        act=settings["model"]["activation"],
        pool=settings["model"]["pool"],
        dropout=settings["model"]["dropout"],
        out_activation=None,
        lr=settings["model"]["lr"],
    )

    with torch.no_grad():
        out: torch.Tensor = model(x)

    print("Output shape:", out.shape)  # (B, num_classes)
