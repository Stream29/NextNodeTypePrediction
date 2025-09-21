"""Prediction module for trained models."""

from pathlib import Path
from typing import List, Dict, Optional, Tuple
import json

import torch
import numpy as np

from .cnn_model import CNNNodePredictor


class ModelPredictor:
    """Interactive predictor for trained models."""

    def __init__(self, model_path: Path, type_mapping_path: Optional[Path] = None):
        """
        Initialize predictor.

        Args:
            model_path: Path to saved model checkpoint
            type_mapping_path: Optional path to type mapping JSON
        """
        # Load model
        self.model = CNNNodePredictor.from_checkpoint(str(model_path))
        self.model.eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        # Load type mapping if provided
        self.type_mapping = None
        self.reverse_mapping = None
        if type_mapping_path and type_mapping_path.exists():
            with open(type_mapping_path, 'r') as f:
                data = json.load(f)
                if 'type_mapping' in data:
                    self.type_mapping = data['type_mapping']
                elif 'metadata' in data and 'type_mapping' in data['metadata']:
                    self.type_mapping = data['metadata']['type_mapping']

                if self.type_mapping:
                    self.reverse_mapping = {
                        int(v): k for k, v in self.type_mapping.items()
                    }

    def prepare_sequence(self, sequence: List[str]) -> torch.Tensor:
        """
        Prepare a sequence for prediction.

        Args:
            sequence: List of node type names or IDs

        Returns:
            Prepared tensor
        """
        # Convert strings to IDs if mapping available
        if self.type_mapping and all(isinstance(s, str) for s in sequence):
            sequence_ids = []
            for node_type in sequence:
                if node_type in self.type_mapping:
                    sequence_ids.append(self.type_mapping[node_type])
                else:
                    print(f"Warning: Unknown node type '{node_type}'")
                    sequence_ids.append(0)  # Use padding token
        else:
            # Assume already IDs or convert strings to ints
            sequence_ids = [int(s) if isinstance(s, str) else s for s in sequence]

        # Pad or truncate
        max_length = self.model.config.max_sequence_length
        if len(sequence_ids) > max_length:
            sequence_ids = sequence_ids[-max_length:]
        else:
            sequence_ids = [0] * (max_length - len(sequence_ids)) + sequence_ids

        # Convert to tensor
        tensor = torch.tensor(sequence_ids, dtype=torch.long).unsqueeze(0)
        return tensor.to(self.device)

    def predict(
        self,
        sequence: List[str],
        top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Predict next node types.

        Args:
            sequence: Input sequence of node types
            top_k: Number of predictions to return

        Returns:
            List of (node_type, probability) tuples
        """
        # Prepare input
        input_tensor = self.prepare_sequence(sequence)

        # Get predictions
        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=-1)

        # Get top-k
        top_probs, top_indices = torch.topk(probs[0], k=min(top_k, probs.size(-1)))

        # Convert to readable format
        results = []
        for idx, prob in zip(top_indices.cpu().numpy(), top_probs.cpu().numpy()):
            if self.reverse_mapping:
                node_type = self.reverse_mapping.get(idx, f"type_{idx}")
            else:
                node_type = f"type_{idx}"
            results.append((node_type, float(prob)))

        return results

    def predict_interactive(self):
        """Run interactive prediction session."""
        print("\n" + "=" * 60)
        print("CNN Node Type Predictor - Interactive Mode")
        print("=" * 60)

        if self.type_mapping:
            print("\nAvailable node types:")
            for node_type in sorted(self.type_mapping.keys()):
                print(f"  - {node_type}")

        print("\nEnter 'quit' to exit")
        print("Enter 'clear' to start a new sequence")
        print("-" * 60)

        current_sequence = []

        while True:
            # Show current sequence
            if current_sequence:
                print(f"\nCurrent sequence: {' -> '.join(current_sequence)}")
            else:
                print("\nCurrent sequence: (empty)")

            # Get input
            user_input = input("\nNext node type (or command): ").strip()

            if user_input.lower() == 'quit':
                print("Exiting...")
                break

            if user_input.lower() == 'clear':
                current_sequence = []
                print("Sequence cleared")
                continue

            # Add to sequence
            if user_input:
                current_sequence.append(user_input)

            # Make prediction
            if current_sequence:
                predictions = self.predict(current_sequence, top_k=5)
                print("\nPredictions for next node:")
                for i, (node_type, prob) in enumerate(predictions, 1):
                    bar = '█' * int(prob * 30)
                    print(f"  {i}. {node_type:20s} {prob:.3f} {bar}")

    def evaluate_sequence(
        self,
        sequence: List[str]
    ) -> Dict[str, float]:
        """
        Evaluate predictions for a complete sequence.

        Args:
            sequence: Complete sequence to evaluate

        Returns:
            Evaluation metrics
        """
        if len(sequence) < 2:
            return {'error': 'Sequence too short'}

        correct = 0
        total = 0
        avg_rank = 0
        avg_prob = 0

        for i in range(1, len(sequence)):
            context = sequence[:i]
            target = sequence[i]

            predictions = self.predict(context, top_k=10)
            pred_types = [p[0] for p in predictions]
            pred_probs = [p[1] for p in predictions]

            # Check if correct
            if target in pred_types:
                rank = pred_types.index(target) + 1
                prob = pred_probs[pred_types.index(target)]

                if rank == 1:
                    correct += 1

                avg_rank += rank
                avg_prob += prob
            else:
                avg_rank += 11  # Penalty for not in top-10
                avg_prob += 0

            total += 1

        return {
            'accuracy': correct / total if total > 0 else 0,
            'avg_rank': avg_rank / total if total > 0 else 0,
            'avg_probability': avg_prob / total if total > 0 else 0,
            'total_predictions': total
        }