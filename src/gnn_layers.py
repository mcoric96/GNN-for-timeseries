from typing import Callable, Literal, Optional, Tuple

import math

import torch
import torch.nn as nn
from torch_geometric.nn import (
    GATv2Conv,
    GCNConv,
    GraphConv,
    SAGEConv,
    knn_graph,
)
from utils import get_activation


class TimeSeriesNodeEncoder(nn.Module):
    """
    Encodes a single-signal time series into a node embedding.
    Given x of shape (B, T, F), we view the graph per batch with F nodes.
    Transpose timeseries to (B, F, T) and project each node's T-length vector into hidden_dim.
    """

    def __init__(self, timesteps: int, hidden_dim: int, bias: bool = True):
        super().__init__()
        self.linear = nn.Linear(timesteps, hidden_dim, bias=bias)
        nn.init.kaiming_uniform_(self.linear.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) -> (B*F, hidden)
        B, T, F = x.shape
        x = x.transpose(1, 2)  # (B, F, T)
        x = x.reshape(B * F, T)
        h = self.linear(x)  # (B*F, hidden)

        return h


class EdgeAttributeMLP(nn.Module):
    """Small MLP to produce edge attributes from pairwise node embeddings.

    edge_attr_dim > 0 enables edge attributes; else we skip.
    """

    def __init__(
        self, in_dim: int, hidden_dim: int, out_dim: int, activation: Callable
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )
        self.activation = activation

    def forward(self, x_i: torch.Tensor, x_j: torch.Tensor) -> torch.Tensor:
        """Compute edge attributes from pairs of node embeddings."""
        e = self.net(torch.cat([x_i, x_j], dim=-1))

        return self.activation(e)


class DynamicGraphLearner(nn.Module):
    """Builds a dynamic kNN graph (in feature space) each forward.

    Returns edge_index, optional edge_attr, and a per-node batch vector.
    """

    def __init__(
        self,
        hidden_dim: int,
        k: int = 8,
        add_self_loops: bool = True,
        edge_attr_dim: int = 0,
        edge_mlp_hidden: int = 64,
        activation: Callable | str = None,
    ):
        super().__init__()
        self.k = k
        self.add_self_loops = add_self_loops
        self.edge_attr_dim = edge_attr_dim
        self.activation = get_activation(activation)

        if edge_attr_dim > 0:
            self.edge_mlp = EdgeAttributeMLP(
                in_dim=2 * hidden_dim,
                hidden_dim=edge_mlp_hidden,
                out_dim=edge_attr_dim,
                activation=self.activation,
            )
        else:
            self.edge_mlp = None

    def forward(
        self, h: torch.Tensor, num_nodes_per_graph: int
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """
        Args:
            h: (B*F, hidden)
            num_nodes_per_graph: F
        Returns:
            edge_index: (2, E)
            edge_attr: (E, edge_attr_dim) or None
            batch_vec: (B*F,) with graph ids 0..B-1
        """
        total_nodes = h.size(0)
        assert total_nodes % num_nodes_per_graph == 0, "B*F must be divisible by F"
        B = total_nodes // num_nodes_per_graph
        # batch vector: [0,0,...,0, 1,1,...,1, ..., B-1]
        batch = torch.arange(B, device=h.device).repeat_interleave(num_nodes_per_graph)

        # Build kNN graph within each batch graph
        edge_index = knn_graph(
            x=h,
            k=self.k,
            batch=batch,
            loop=self.add_self_loops,
        )  # (2, E)

        edge_attr = None
        if self.edge_mlp is not None:
            # Compute edge attributes from node pairs
            src, dst = edge_index  # messages from src -> dst
            x_i = h[dst]
            x_j = h[src]
            edge_attr = self.edge_mlp(x_i, x_j)  # (E, edge_attr_dim)

        return edge_index, edge_attr, batch


class MessagePassingBlock(nn.Module):
    """Stack of message passing layers (choose conv type) with norm & dropout.

    Edge_attr is passed when supported; otherwise an edge_weight is derived by a
    learned projection to a scalar (sigmoid) and used when available (e.g., GCNConv).
    """

    def __init__(
        self,
        hidden_dim: int,
        num_layers: int = 3,
        conv_type: Literal["gcn", "sage", "gatv2", "graphconv"] = "gatv2",
        activation: Callable | str = "linear",
        dropout: float = 0.0,
        heads: int = 4,
        edge_attr_dim: int = 0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.conv_type = conv_type
        self.dropout = nn.Dropout(dropout)
        self.activation = get_activation(activation)
        self.edge_attr_dim = edge_attr_dim
        self.heads = heads
        self.edge_attr_to_weight = None

        if edge_attr_dim > 0 and conv_type in {"gcn", "graphconv"}:
            # Project edge_attr to scalar weight in [0,1]
            self.edge_attr_to_weight = nn.Sequential(
                nn.Linear(edge_attr_dim, 1),
                nn.Sigmoid(),
            )

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for _ in range(num_layers):
            if conv_type == "gcn":
                conv = GCNConv(
                    hidden_dim, hidden_dim, add_self_loops=False, normalize=True
                )
            elif conv_type == "sage":
                conv = SAGEConv(hidden_dim, hidden_dim, normalize=True)
            elif conv_type == "gatv2":
                # Use edge_dim if edge attributes provided
                edge_dim = edge_attr_dim if edge_attr_dim > 0 else None
                conv = GATv2Conv(
                    in_channels=hidden_dim,
                    out_channels=(
                        hidden_dim // heads if hidden_dim % heads == 0 else hidden_dim
                    ),
                    heads=heads,
                    add_self_loops=False,
                    edge_dim=edge_dim,
                    concat=True if hidden_dim % heads == 0 else False,
                )
            elif conv_type == "graphconv":
                conv = GraphConv(hidden_dim, hidden_dim, aggr="mean")
            else:
                raise ValueError(f"Unknown conv_type: {conv_type}")

            self.convs.append(conv)
            self.norms.append(nn.LayerNorm(hidden_dim))

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Performs the forward pass of the GNN model through a sequence of convolutional, normalization,
        activation, and dropout layers.
        Args:
            x (torch.Tensor): Node feature matrix of shape [num_nodes, num_features].
            edge_index (torch.Tensor): Graph connectivity in COO format with shape [2, num_edges].
            edge_attr (torch.Tensor, optional): Edge feature matrix of shape [num_edges, num_edge_features].
                Used for certain convolution layers that support edge attributes.
        Returns:
            torch.Tensor: Output node features after passing through all layers.
        Logic:
            - Iterates through pairs of convolutional layers (`self.convs`) and normalization layers (`self.norms`).
            - For each layer:
                - If the convolution is GCNConv or GraphConv and edge attributes are provided,
                  computes edge weights from edge attributes and applies the convolution with these weights.
                - If the convolution is GATv2Conv, applies the convolution using edge attributes.
                - Otherwise, applies the convolution without edge attributes.
                - Applies the activation function (`self.activation`).
                - Applies normalization (`self.norm`).
                - Applies dropout (`self.dropout`).
            - Returns the final node features after all layers.
        Components:
            - Convolutional layers: Can be GCNConv, GraphConv, or GATv2Conv, each handling edge attributes differently.
            - Normalization layers: Applied after each convolution to stabilize training.
            - Activation function: Non-linearity applied after normalization.
            - Dropout: Regularization applied after activation to prevent overfitting.
        """

        for conv, norm in zip(self.convs, self.norms):
            if (
                isinstance(conv, (GCNConv, GraphConv))
                and self.edge_attr_to_weight is not None
                and edge_attr is not None
            ):
                edge_weight = self.edge_attr_to_weight(edge_attr).squeeze(-1)
                x = conv(x, edge_index, edge_weight=edge_weight)
            elif isinstance(conv, GATv2Conv):
                x = conv(x, edge_index, edge_attr=edge_attr)
            else:
                x = conv(x, edge_index)

            x = self.activation(x)
            x = norm(x)
            x = self.dropout(x)

        return x
