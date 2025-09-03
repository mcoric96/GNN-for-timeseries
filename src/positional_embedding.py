import torch
import torch.nn as nn


class PositionalEmbedding(nn.Module):
    """
    A PyTorch module that adds learnable positional embeddings to input tensors.
    This module creates a positional embedding parameter for each timestep, which is added to the input tensor
    during the forward pass. The positional embeddings help the model to incorporate information about the
    position of each element in the sequence.
    Args:
        timesteps (int): The number of timesteps (sequence length) for which positional embeddings are created.
        embedding_dim (int): The dimensionality of each positional embedding vector.
    Attributes:
        positional_embedding (nn.Parameter): Learnable positional embedding tensor of shape (1, timesteps, embedding_dim).
    Forward Args:
        x (torch.Tensor): Input tensor of shape (batch, timesteps, embedding_dim).
    Returns:
        torch.Tensor: Output tensor with positional embeddings added, of shape (batch, timesteps, embedding_dim).
    """

    def __init__(self, timesteps: int, embedding_dim: int):
        super().__init__()
        # learnable positional embedding for each timestep
        self.positional_embedding = nn.Parameter(
            torch.randn(1, timesteps, embedding_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional embedding tensor to input tensor."""
        # x: (batch, timesteps, embedding_dim)
        x = x + self.positional_embedding[:, : x.shape[1], :]
        return x
