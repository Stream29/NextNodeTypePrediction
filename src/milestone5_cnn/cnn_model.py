"""CNN model for node type prediction."""

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


@dataclass
class CNNConfig:
    """Configuration for CNN model."""

    vocab_size: int  # Number of unique node types
    embedding_dim: int = 64
    num_filters: int = 100
    filter_sizes: Tuple[int, ...] = (3, 4, 5)
    dropout_rate: float = 0.5
    max_sequence_length: int = 50

    def to_dict(self) -> dict:
        """Convert config to dictionary."""
        return {
            'vocab_size': self.vocab_size,
            'embedding_dim': self.embedding_dim,
            'num_filters': self.num_filters,
            'filter_sizes': list(self.filter_sizes),
            'dropout_rate': self.dropout_rate,
            'max_sequence_length': self.max_sequence_length
        }

    @classmethod
    def from_dict(cls, config_dict: dict) -> 'CNNConfig':
        """Create config from dictionary."""
        config_dict = config_dict.copy()
        if 'filter_sizes' in config_dict:
            config_dict['filter_sizes'] = tuple(config_dict['filter_sizes'])
        return cls(**config_dict)


class CNNNodePredictor(nn.Module):
    """
    CNN model for predicting next node type in a sequence.

    Uses multiple convolutional filters of different sizes to capture
    n-gram patterns in the node sequences.
    """

    def __init__(self, config: CNNConfig):
        """
        Initialize CNN model.

        Args:
            config: Model configuration
        """
        super().__init__()
        self.config = config

        # Embedding layer
        self.embedding = nn.Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.embedding_dim,
            padding_idx=0  # Reserve 0 for padding
        )

        # Convolutional layers with different kernel sizes
        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=config.embedding_dim,
                out_channels=config.num_filters,
                kernel_size=fs
            )
            for fs in config.filter_sizes
        ])

        # Dropout for regularization
        self.dropout = nn.Dropout(config.dropout_rate)

        # Fully connected layer for final prediction
        self.fc = nn.Linear(
            len(config.filter_sizes) * config.num_filters,
            config.vocab_size
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize model weights."""
        # Initialize embeddings
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)

        # Initialize conv layers
        for conv in self.convs:
            nn.init.kaiming_normal_(conv.weight)
            nn.init.zeros_(conv.bias)

        # Initialize FC layer
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.

        Args:
            x: Input tensor of shape (batch_size, sequence_length)

        Returns:
            Output tensor of shape (batch_size, vocab_size)
        """
        # Embed input sequences
        # Shape: (batch_size, seq_len) -> (batch_size, seq_len, embed_dim)
        embedded = self.embedding(x)

        # Transpose for conv1d
        # Shape: (batch_size, seq_len, embed_dim) -> (batch_size, embed_dim, seq_len)
        embedded = embedded.transpose(1, 2)

        # Apply convolutions and max pooling
        conv_outputs = []
        for conv in self.convs:
            # Shape: (batch_size, num_filters, conv_seq_len)
            conv_out = F.relu(conv(embedded))

            # Max pool over sequence dimension
            # Shape: (batch_size, num_filters, 1) -> (batch_size, num_filters)
            # Use global max pooling
            pooled, _ = torch.max(conv_out, dim=2)

            conv_outputs.append(pooled)

        # Concatenate all conv outputs
        # Shape: (batch_size, len(filter_sizes) * num_filters)
        concatenated = torch.cat(conv_outputs, dim=1)

        # Apply dropout
        dropped = self.dropout(concatenated)

        # Final prediction
        # Shape: (batch_size, vocab_size)
        output = self.fc(dropped)

        return output

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict probabilities for next node type.

        Args:
            x: Input tensor

        Returns:
            Probability distribution over node types
        """
        with torch.no_grad():
            logits = self.forward(x)
            probs = F.softmax(logits, dim=-1)
        return probs

    def predict(self, x: torch.Tensor, top_k: int = 1) -> torch.Tensor:
        """
        Predict top-k most likely next node types.

        Args:
            x: Input tensor
            top_k: Number of predictions to return

        Returns:
            Top-k predicted node type indices
        """
        probs = self.predict_proba(x)
        _, indices = torch.topk(probs, k=min(top_k, probs.size(-1)), dim=-1)
        return indices

    def save_onnx(self, path: str, example_input: Optional[torch.Tensor] = None):
        """
        Export model to ONNX format.

        Args:
            path: Path to save ONNX model
            example_input: Example input tensor for tracing
        """
        if example_input is None:
            # Create dummy input
            example_input = torch.randint(
                0, self.config.vocab_size,
                (1, self.config.max_sequence_length)
            )

        # Export to ONNX
        torch.onnx.export(
            self,
            example_input,
            path,
            export_params=True,
            opset_version=11,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch_size', 1: 'sequence_length'},
                'output': {0: 'batch_size'}
            }
        )

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str) -> 'CNNNodePredictor':
        """
        Load model from checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file

        Returns:
            Loaded model
        """
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        config = CNNConfig.from_dict(checkpoint['config'])
        model = cls(config)
        model.load_state_dict(checkpoint['model_state_dict'])
        return model

    def save_checkpoint(self, path: str, **kwargs):
        """
        Save model checkpoint.

        Args:
            path: Path to save checkpoint
            **kwargs: Additional data to save
        """
        checkpoint = {
            'config': self.config.to_dict(),
            'model_state_dict': self.state_dict(),
            **kwargs
        }
        torch.save(checkpoint, path)