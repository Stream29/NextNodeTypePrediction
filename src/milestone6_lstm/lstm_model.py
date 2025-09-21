import torch
import torch.nn as nn
from typing import Optional, Tuple


class LSTMModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(
            hidden_dim * self.num_directions,
            vocab_size
        )

    def forward(
        self,
        x: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        batch_size, seq_len = x.shape

        embedded = self.embedding(x)
        embedded = self.dropout(embedded)

        lstm_out, hidden = self.lstm(embedded, hidden)

        lstm_out = self.dropout(lstm_out)

        output = self.fc(lstm_out[:, -1, :])

        return output, hidden

    def init_hidden(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        h0 = torch.zeros(
            self.num_layers * self.num_directions,
            batch_size,
            self.hidden_dim,
            device=device
        )
        c0 = torch.zeros(
            self.num_layers * self.num_directions,
            batch_size,
            self.hidden_dim,
            device=device
        )
        return h0, c0

    def export_onnx(self, onnx_path: str, seq_length: int = 10):
        self.eval()
        dummy_input = torch.randint(0, self.vocab_size, (1, seq_length))

        torch.onnx.export(
            self,
            (dummy_input, None),
            onnx_path,
            input_names=['input'],
            output_names=['output', 'hidden_h', 'hidden_c'],
            dynamic_axes={
                'input': {0: 'batch_size', 1: 'sequence_length'},
                'output': {0: 'batch_size'},
                'hidden_h': {1: 'batch_size'},
                'hidden_c': {1: 'batch_size'}
            },
            opset_version=11
        )
        print(f"Model exported to {onnx_path}")