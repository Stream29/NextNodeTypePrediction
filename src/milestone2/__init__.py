"""
Milestone 2: Training Data Preparation

This package converts DSL files into training data:
- Find all zero in-degree nodes as sequence starts
- Use DFS to extract all possible sequences
- Handle branches by duplicating common prefixes
- Convert sequences to training samples
"""

from .data_converter import (
    TrainingDataConverter,
    TrainingSequence,
    TrainingDataset
)

__all__ = [
    'TrainingDataConverter',
    'TrainingSequence',
    'TrainingDataset'
]