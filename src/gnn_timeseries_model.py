from typing import Callable, Literal, Optional

import pytorch_lightning as pl
import torch
import torch.nn as nn
from gnn_layers import DynamicGraphLearner, MessagePassingBlock, TimeSeriesNodeEncoder
from positional_embedding import PositionalEmbedding
from torch_geometric.nn import (
    global_mean_pool,
)
from torch_geometric.nn.pool import global_max_pool
from utils import get_activation


class TimeSeriesGNN(pl.LightningModule):
    """PyTorch Lightning model wrapping the time→graph pipeline with dynamic edges."""

    def __init__(
        self,
        loss_function: Callable,
        timesteps: int,
        num_features: int,
        hidden_dim: int = 128,
        gnn_layers: int = 3,
        conv_type: Literal["gcn", "sage", "gatv2", "graphconv"] = "gatv2",
        act: Optional[Callable] = "relu",
        dropout: float = 0.0,
        heads: int = 4,
        # dynamic edge learning
        k: int = 8,
        edge_attr_dim: int = 0,
        edge_mlp_hidden: int = 64,
        # output
        out_dim: int = 1,
        out_activation: Callable | str = None,
        pool: Literal["mean", "max"] = "mean",
        # training
        lr: float = 1e-3,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.loss_function = loss_function

        self.timesteps = timesteps
        self.num_features = num_features
        self.hidden_dim = hidden_dim
        self.lr = lr

        self.activation = get_activation(act)
        self.pool = pool

        self.positional_embedding = PositionalEmbedding(timesteps, num_features)
        self.node_encoder = TimeSeriesNodeEncoder(timesteps, hidden_dim)

        self.graph_learner = DynamicGraphLearner(
            hidden_dim=hidden_dim,
            k=k,
            add_self_loops=True,
            edge_attr_dim=edge_attr_dim,
            edge_mlp_hidden=edge_mlp_hidden,
            activation=self.activation,
        )

        self.gnn = MessagePassingBlock(
            hidden_dim=hidden_dim,
            num_layers=gnn_layers,
            conv_type=conv_type,
            activation=self.activation,
            dropout=dropout,
            heads=heads,
            edge_attr_dim=edge_attr_dim,
        )

        self.out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, out_dim),
        )

        self.out_activation = (
            None if out_activation is None else get_activation(out_activation)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Tensor of shape (B, T, F)
        Returns:
            y_hat: Tensor of shape (B, out_dim)
        """
        B, T, F = x.shape
        assert (
            T == self.timesteps and F == self.num_features
        ), f"Expected x of shape (B,{self.timesteps},{self.num_features}), got {x.shape}"

        # 1) add positional embedding information to time series data
        x = self.positional_embedding(x)  # (B, T, F)

        # 2) encode each signal's time series into a node embedding
        h = self.node_encoder(x)  # (B*F, hidden)

        # 3) dynamic edge learning (kNN per graph in the current embedding space)
        edge_index, edge_attr, batch_vec = self.graph_learner(h, num_nodes_per_graph=F)

        # 4) message passing block
        h = self.gnn(h, edge_index, edge_attr)  # (B*F, hidden)

        # 5) graph readout (pool over nodes per graph)
        if self.pool == "max":
            g = global_max_pool(h, batch_vec)
        else:
            g = global_mean_pool(h, batch_vec)  # (B, hidden)

        # 6) output head
        y_hat = self.out(g)  # (B, out_dim)

        # 7) optional output activation
        if self.out_activation is not None:
            y_hat = self.out_activation(y_hat)

        return y_hat

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)

    def training_step(self, batch, batch_idx):
        x, y = batch  # expect (x: (B,T,F), y: (B,out_dim) or (B,))
        y_hat = self.forward(x)

        if y.dim() == 1:
            y = y.unsqueeze(-1)

        loss = self.loss_function(y_hat, y)
        self.log("train_loss", loss, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.forward(x)

        if y.dim() == 1:
            y = y.unsqueeze(-1)

        loss = self.loss_function(y_hat, y)
        self.log("val_loss", loss, prog_bar=True)

        return loss
