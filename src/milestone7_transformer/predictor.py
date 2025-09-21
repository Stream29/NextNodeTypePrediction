import torch
import numpy as np
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import json
from .transformer_model import TransformerModel


class TransformerPredictor:
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[str] = None
    ):
        self.device = torch.device(
            device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        )
        self.model: Optional[TransformerModel] = None
        self.type_mapper: Optional[Dict[int, str]] = None
        self.model_config: Dict = {}

        if model_path:
            self.load_model(model_path)

    def load_model(self, checkpoint_path: str, mapper_path: Optional[str] = None):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model_config = {
            'vocab_size': checkpoint.get('vocab_size', 100),
            'd_model': checkpoint.get('d_model', 256),
            'nhead': checkpoint.get('nhead', 8),
            'num_encoder_layers': checkpoint.get('num_encoder_layers', 4),
            'dim_feedforward': checkpoint.get('dim_feedforward', 1024),
            'max_seq_length': checkpoint.get('max_seq_length', 512)
        }

        self.model = TransformerModel(
            vocab_size=self.model_config['vocab_size'],
            d_model=self.model_config['d_model'],
            nhead=self.model_config['nhead'],
            num_encoder_layers=self.model_config['num_encoder_layers'],
            dim_feedforward=self.model_config['dim_feedforward'],
            max_seq_length=self.model_config['max_seq_length']
        ).to(self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        if mapper_path:
            self.load_type_mapper(mapper_path)

        print(f"Model loaded from {checkpoint_path}")

    def load_type_mapper(self, mapper_path: str):
        with open(mapper_path, 'r') as f:
            data = json.load(f)
            self.type_mapper = {int(k): v for k, v in data.get('reverse_mapping', {}).items()}
        print(f"Type mapper loaded from {mapper_path}")

    def predict_next_node_type(
        self,
        sequence: List[int],
        top_k: int = 5,
        temperature: float = 1.0
    ) -> List[Tuple[int, float]]:
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")

        self.model.eval()

        input_tensor = torch.tensor([sequence], dtype=torch.long).to(self.device)

        with torch.no_grad():
            src_key_padding_mask = (input_tensor == 0)

            output = self.model(input_tensor, src_key_padding_mask=src_key_padding_mask)

            output = output / temperature

            probs = torch.softmax(output, dim=-1)

            top_probs, top_indices = torch.topk(probs[0], min(top_k, probs.size(-1)))

            predictions = [
                (idx.item(), prob.item())
                for idx, prob in zip(top_indices, top_probs)
            ]

        return predictions

    def predict_with_names(
        self,
        sequence: List[int],
        top_k: int = 5,
        temperature: float = 1.0
    ) -> List[Tuple[str, float]]:
        if self.type_mapper is None:
            raise ValueError("Type mapper not loaded. Call load_type_mapper() first.")

        predictions = self.predict_next_node_type(sequence, top_k, temperature)

        named_predictions = []
        for node_id, prob in predictions:
            node_type = self.type_mapper.get(node_id, f"unknown_{node_id}")
            named_predictions.append((node_type, prob))

        return named_predictions

    def predict_sequence(
        self,
        initial_sequence: List[int],
        max_length: int = 20,
        temperature: float = 1.0,
        stop_on_end: bool = True
    ) -> List[int]:
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")

        sequence = initial_sequence.copy()
        self.model.eval()

        for _ in range(max_length - len(initial_sequence)):
            with torch.no_grad():
                input_tensor = torch.tensor([sequence], dtype=torch.long).to(self.device)

                src_key_padding_mask = (input_tensor == 0)

                output = self.model(input_tensor, src_key_padding_mask=src_key_padding_mask)

                output = output / temperature

                probs = torch.softmax(output, dim=-1)

                next_token = torch.multinomial(probs[0], 1).item()

                sequence.append(next_token)

                if stop_on_end and next_token == 2:
                    break

        return sequence

    def evaluate_accuracy(
        self,
        test_sequences: List[List[int]],
        test_labels: List[int]
    ) -> Tuple[float, Dict[str, float]]:
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")

        self.model.eval()
        correct = 0
        total = 0
        type_correct: Dict[int, int] = {}
        type_total: Dict[int, int] = {}

        with torch.no_grad():
            for seq, label in zip(test_sequences, test_labels):
                input_tensor = torch.tensor([seq], dtype=torch.long).to(self.device)

                src_key_padding_mask = (input_tensor == 0)

                output = self.model(input_tensor, src_key_padding_mask=src_key_padding_mask)

                _, predicted = torch.max(output, 1)
                pred_id = predicted.item()

                if pred_id == label:
                    correct += 1
                    type_correct[label] = type_correct.get(label, 0) + 1

                total += 1
                type_total[label] = type_total.get(label, 0) + 1

        overall_accuracy = correct / total if total > 0 else 0

        type_accuracies = {}
        if self.type_mapper:
            for node_id, count in type_total.items():
                acc = type_correct.get(node_id, 0) / count
                node_name = self.type_mapper.get(node_id, f"unknown_{node_id}")
                type_accuracies[node_name] = acc

        return overall_accuracy, type_accuracies

    def get_attention_weights(
        self,
        sequence: List[int]
    ) -> torch.Tensor:
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")

        self.model.eval()

        input_tensor = torch.tensor([sequence], dtype=torch.long).to(self.device)

        with torch.no_grad():
            src_key_padding_mask = (input_tensor == 0)

            _ = self.model(input_tensor, src_key_padding_mask=src_key_padding_mask)

        return torch.zeros(1, 1)