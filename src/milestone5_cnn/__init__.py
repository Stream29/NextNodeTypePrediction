"""
Milestone 3: CNN Model for Node Type Prediction

This package implements:
- CNN model architecture for sequence prediction
- Training and evaluation pipeline
- Model export to ONNX format
- Interactive CLI for model interaction
"""

from .cnn_model import CNNNodePredictor, CNNConfig
from .trainer import ModelTrainer, TrainingConfig
from .predictor import ModelPredictor

__all__ = [
    'CNNNodePredictor',
    'CNNConfig',
    'ModelTrainer',
    'TrainingConfig',
    'ModelPredictor'
]