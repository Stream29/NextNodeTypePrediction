"""Training module for CNN model."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pickle

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from .cnn_model import CNNNodePredictor, CNNConfig


@dataclass
class TrainingConfig:
    """Configuration for model training."""

    batch_size: int = 32
    learning_rate: float = 0.001
    num_epochs: int = 10
    validation_split: float = 0.2
    test_split: float = 0.1
    early_stopping_patience: int = 3
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    random_seed: int = 42


class SequenceDataset(Dataset):
    """Dataset for sequence prediction."""

    def __init__(
        self,
        contexts: List[List[int]],
        targets: List[List[int]],
        distributions: Optional[List[Dict[int, float]]] = None,
        max_length: int = 50
    ):
        """
        Initialize dataset.

        Args:
            contexts: List of context sequences
            targets: List of target node types
            distributions: Optional probability distributions for targets
            max_length: Maximum sequence length
        """
        self.contexts = contexts
        self.targets = targets
        self.distributions = distributions
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.contexts)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get a single sample."""
        context = self.contexts[idx]
        target_list = self.targets[idx]

        # Pad or truncate context
        if len(context) > self.max_length:
            context = context[-self.max_length:]
        else:
            context = [0] * (self.max_length - len(context)) + context

        # Convert to tensors
        context_tensor = torch.tensor(context, dtype=torch.long)

        # For simplicity, use the first target if multiple exist
        # In a more sophisticated approach, we'd handle the distribution
        target = target_list[0] if isinstance(target_list, list) else target_list
        target_tensor = torch.tensor(target, dtype=torch.long)

        return context_tensor, target_tensor


class ModelTrainer:
    """Trainer for CNN node prediction model."""

    def __init__(
        self,
        model: CNNNodePredictor,
        config: TrainingConfig = None
    ):
        """
        Initialize trainer.

        Args:
            model: CNN model to train
            config: Training configuration
        """
        self.model = model
        self.config = config or TrainingConfig()
        self.device = torch.device(self.config.device)
        self.model.to(self.device)

        # Training history
        self.history: Dict[str, List] = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }

    def load_training_data(self, data_path: Path) -> Tuple[Dataset, Dataset, Dataset]:
        """
        Load and prepare training data.

        Args:
            data_path: Path to training data file

        Returns:
            Tuple of (train_dataset, val_dataset, test_dataset)
        """
        # Load data
        if data_path.suffix == '.json':
            with open(data_path, 'r') as f:
                data = json.load(f)
        else:
            with open(data_path, 'rb') as f:
                data = pickle.load(f)

        contexts = data['contexts']
        targets = data['targets']
        distributions = data.get('distributions')

        # Split data
        indices = list(range(len(contexts)))
        np.random.seed(self.config.random_seed)

        # First split: separate test set
        train_val_indices, test_indices = train_test_split(
            indices,
            test_size=self.config.test_split,
            random_state=self.config.random_seed
        )

        # Second split: separate train and validation
        train_indices, val_indices = train_test_split(
            train_val_indices,
            test_size=self.config.validation_split,
            random_state=self.config.random_seed
        )

        # Create datasets
        max_length = self.model.config.max_sequence_length

        train_dataset = SequenceDataset(
            [contexts[i] for i in train_indices],
            [targets[i] for i in train_indices],
            [distributions[i] for i in train_indices] if distributions else None,
            max_length
        )

        val_dataset = SequenceDataset(
            [contexts[i] for i in val_indices],
            [targets[i] for i in val_indices],
            [distributions[i] for i in val_indices] if distributions else None,
            max_length
        )

        test_dataset = SequenceDataset(
            [contexts[i] for i in test_indices],
            [targets[i] for i in test_indices],
            [distributions[i] for i in test_indices] if distributions else None,
            max_length
        )

        return train_dataset, val_dataset, test_dataset

    def train_epoch(
        self,
        dataloader: DataLoader,
        optimizer: optim.Optimizer,
        criterion: nn.Module
    ) -> Tuple[float, float]:
        """
        Train for one epoch.

        Returns:
            Tuple of (average_loss, accuracy)
        """
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        for batch_idx, (contexts, targets) in enumerate(dataloader):
            contexts = contexts.to(self.device)
            targets = targets.to(self.device)

            # Forward pass
            outputs = self.model(contexts)
            loss = criterion(outputs, targets)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Statistics
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()

        avg_loss = total_loss / len(dataloader)
        accuracy = correct / total

        return avg_loss, accuracy

    def evaluate(
        self,
        dataloader: DataLoader,
        criterion: nn.Module
    ) -> Tuple[float, float]:
        """
        Evaluate model on dataset.

        Returns:
            Tuple of (average_loss, accuracy)
        """
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for contexts, targets in dataloader:
                contexts = contexts.to(self.device)
                targets = targets.to(self.device)

                outputs = self.model(contexts)
                loss = criterion(outputs, targets)

                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += targets.size(0)
                correct += (predicted == targets).sum().item()

        avg_loss = total_loss / len(dataloader)
        accuracy = correct / total

        return avg_loss, accuracy

    def train(
        self,
        train_dataset: Dataset,
        val_dataset: Dataset,
        save_path: Optional[Path] = None
    ) -> Dict:
        """
        Train the model.

        Args:
            train_dataset: Training dataset
            val_dataset: Validation dataset
            save_path: Optional path to save best model

        Returns:
            Training results
        """
        # Create dataloaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False
        )

        # Setup training
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config.learning_rate
        )

        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0

        print(f"Starting training on {self.device}")
        print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

        for epoch in range(self.config.num_epochs):
            # Train
            train_loss, train_acc = self.train_epoch(
                train_loader, optimizer, criterion
            )

            # Validate
            val_loss, val_acc = self.evaluate(val_loader, criterion)

            # Record history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)

            print(f"Epoch {epoch+1}/{self.config.num_epochs}:")
            print(f"  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
            print(f"  Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0

                # Save best model
                if save_path:
                    self.model.save_checkpoint(
                        save_path,
                        epoch=epoch,
                        val_loss=val_loss,
                        val_acc=val_acc
                    )
                    print(f"  Saved best model to {save_path}")
            else:
                patience_counter += 1
                if patience_counter >= self.config.early_stopping_patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        return {
            'history': self.history,
            'best_val_loss': best_val_loss,
            'final_epoch': epoch + 1
        }

    def test(self, test_dataset: Dataset) -> Dict:
        """
        Test the model.

        Args:
            test_dataset: Test dataset

        Returns:
            Test results
        """
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.config.batch_size,
            shuffle=False
        )

        criterion = nn.CrossEntropyLoss()
        test_loss, test_acc = self.evaluate(test_loader, criterion)

        print(f"\nTest Results:")
        print(f"  Loss: {test_loss:.4f}")
        print(f"  Accuracy: {test_acc:.4f}")

        return {
            'test_loss': test_loss,
            'test_accuracy': test_acc
        }