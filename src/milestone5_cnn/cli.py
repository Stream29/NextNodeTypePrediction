#!/usr/bin/env python3

"""
Milestone 5 CLI: CNN Model Training and Prediction

Commands:
- train: Train a CNN model
- predict: Make predictions with trained model
- evaluate: Evaluate model on test data
- export: Export model to ONNX format
- interactive: Run interactive prediction session
"""

import argparse
import json
from pathlib import Path
from typing import Optional
import pickle

import torch
import numpy as np

from src.milestone5_cnn import (
    CNNNodePredictor,
    CNNConfig,
    ModelTrainer,
    TrainingConfig,
    ModelPredictor
)


def cmd_train(args):
    """Train a CNN model."""
    data_path = Path(args.data)

    if not data_path.exists():
        print(f"Error: Training data not found: {data_path}")
        return 1

    # Load metadata to get vocab size
    print(f"Loading training data from: {data_path}")

    if data_path.suffix == '.json':
        with open(data_path, 'r') as f:
            data = json.load(f)
    else:
        with open(data_path, 'rb') as f:
            data = pickle.load(f)

    # Get vocab size from metadata
    if 'metadata' in data and 'num_types' in data['metadata']:
        vocab_size = data['metadata']['num_types']
    elif 'metadata' in data and 'type_mapping' in data['metadata']:
        vocab_size = len(data['metadata']['type_mapping'])
    else:
        # Try to infer from data
        all_types = set()
        for context in data.get('contexts', []):
            all_types.update(context)
        for targets in data.get('targets', []):
            if isinstance(targets, list):
                all_types.update(targets)
            else:
                all_types.add(targets)
        vocab_size = max(all_types) + 1 if all_types else 10

    print(f"Vocabulary size: {vocab_size}")

    # Create model configuration
    model_config = CNNConfig(
        vocab_size=vocab_size,
        embedding_dim=args.embedding_dim or 64,
        num_filters=args.num_filters or 100,
        filter_sizes=tuple(args.filter_sizes) if args.filter_sizes else (3, 4, 5),
        dropout_rate=args.dropout or 0.5,
        max_sequence_length=args.max_length or 50
    )

    print(f"\nModel Configuration:")
    print(f"  Embedding dim: {model_config.embedding_dim}")
    print(f"  Num filters: {model_config.num_filters}")
    print(f"  Filter sizes: {model_config.filter_sizes}")
    print(f"  Dropout rate: {model_config.dropout_rate}")
    print(f"  Max sequence length: {model_config.max_sequence_length}")

    # Create model
    model = CNNNodePredictor(model_config)
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create training configuration
    training_config = TrainingConfig(
        batch_size=args.batch_size or 32,
        learning_rate=args.learning_rate or 0.001,
        num_epochs=args.epochs or 10,
        validation_split=args.val_split or 0.2,
        test_split=args.test_split or 0.1,
        early_stopping_patience=args.patience or 3
    )

    print(f"\nTraining Configuration:")
    print(f"  Batch size: {training_config.batch_size}")
    print(f"  Learning rate: {training_config.learning_rate}")
    print(f"  Epochs: {training_config.num_epochs}")
    print(f"  Device: {training_config.device}")

    # Create trainer
    trainer = ModelTrainer(model, training_config)

    # Load and split data
    print(f"\nPreparing datasets...")
    train_dataset, val_dataset, test_dataset = trainer.load_training_data(data_path)

    # Train model
    print(f"\nStarting training...")
    print("-" * 60)

    save_path = Path(args.output) if args.output else Path("cnn_model.pt")
    results = trainer.train(train_dataset, val_dataset, save_path)

    # Test model
    if not args.skip_test:
        print("\nEvaluating on test set...")
        test_results = trainer.test(test_dataset)

    # Save training history
    if args.save_history:
        history_path = save_path.with_suffix('.history.json')
        with open(history_path, 'w') as f:
            json.dump({
                'config': model_config.to_dict(),
                'training_config': {
                    'batch_size': training_config.batch_size,
                    'learning_rate': training_config.learning_rate,
                    'num_epochs': training_config.num_epochs
                },
                'history': trainer.history,
                'test_results': test_results if not args.skip_test else None
            }, f, indent=2)
        print(f"\nSaved training history to: {history_path}")

    print("\n✓ Training complete!")
    return 0


def cmd_predict(args):
    """Make predictions with trained model."""
    model_path = Path(args.model)

    if not model_path.exists():
        print(f"Error: Model not found: {model_path}")
        return 1

    # Load type mapping if provided
    type_mapping_path = Path(args.mapping) if args.mapping else None

    # Create predictor
    predictor = ModelPredictor(model_path, type_mapping_path)

    # Parse input sequence
    sequence = args.sequence.split(',')
    sequence = [s.strip() for s in sequence]

    print(f"\nInput sequence: {' -> '.join(sequence)}")
    print("-" * 60)

    # Make predictions
    predictions = predictor.predict(sequence, top_k=args.top_k or 5)

    print("\nPredictions for next node:")
    for i, (node_type, prob) in enumerate(predictions, 1):
        bar = '█' * int(prob * 30)
        print(f"{i}. {node_type:20s} {prob:.4f} {bar}")

    # Output JSON if requested
    if args.json:
        output = {
            'input_sequence': sequence,
            'predictions': [
                {'type': t, 'probability': p}
                for t, p in predictions
            ]
        }
        print(f"\n{json.dumps(output, indent=2)}")

    return 0


def cmd_evaluate(args):
    """Evaluate model on test sequences."""
    model_path = Path(args.model)
    test_path = Path(args.test)

    if not model_path.exists():
        print(f"Error: Model not found: {model_path}")
        return 1

    if not test_path.exists():
        print(f"Error: Test file not found: {test_path}")
        return 1

    # Load test sequences
    with open(test_path, 'r') as f:
        test_data = json.load(f)

    if 'sequences' in test_data:
        sequences = test_data['sequences']
    else:
        sequences = test_data

    # Create predictor
    type_mapping_path = Path(args.mapping) if args.mapping else None
    predictor = ModelPredictor(model_path, type_mapping_path)

    print(f"Evaluating {len(sequences)} sequences...")

    total_metrics = {
        'accuracy': 0,
        'avg_rank': 0,
        'avg_probability': 0
    }

    for seq_data in sequences:
        if isinstance(seq_data, dict):
            sequence = seq_data.get('node_types', seq_data.get('types', []))
        else:
            sequence = seq_data

        if len(sequence) < 2:
            continue

        metrics = predictor.evaluate_sequence(sequence)

        total_metrics['accuracy'] += metrics['accuracy']
        total_metrics['avg_rank'] += metrics['avg_rank']
        total_metrics['avg_probability'] += metrics['avg_probability']

    # Average metrics
    num_sequences = len([s for s in sequences if len(s) >= 2])
    for key in total_metrics:
        total_metrics[key] /= num_sequences

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Sequences evaluated: {num_sequences}")
    print(f"Accuracy (top-1): {total_metrics['accuracy']:.4f}")
    print(f"Average rank: {total_metrics['avg_rank']:.2f}")
    print(f"Average probability: {total_metrics['avg_probability']:.4f}")

    return 0


def cmd_export(args):
    """Export model to ONNX format."""
    model_path = Path(args.model)
    output_path = Path(args.output)

    if not model_path.exists():
        print(f"Error: Model not found: {model_path}")
        return 1

    print(f"Loading model from: {model_path}")
    model = CNNNodePredictor.from_checkpoint(str(model_path))
    model.eval()

    print(f"Exporting to ONNX: {output_path}")
    model.save_onnx(str(output_path))

    print(f"✓ Model exported successfully")
    print(f"  Output: {output_path}")
    print(f"  Input shape: (batch_size, {model.config.max_sequence_length})")
    print(f"  Output shape: (batch_size, {model.config.vocab_size})")

    return 0


def cmd_interactive(args):
    """Run interactive prediction session."""
    model_path = Path(args.model)

    if not model_path.exists():
        print(f"Error: Model not found: {model_path}")
        return 1

    type_mapping_path = Path(args.mapping) if args.mapping else None

    predictor = ModelPredictor(model_path, type_mapping_path)
    predictor.predict_interactive()

    return 0


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Milestone 3: CNN Model Training CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Train command
    train_parser = subparsers.add_parser('train', help='Train a CNN model')
    train_parser.add_argument('data', help='Training data file (from milestone2)')
    train_parser.add_argument('-o', '--output', help='Output model path')
    train_parser.add_argument('-e', '--epochs', type=int, help='Number of epochs')
    train_parser.add_argument('-b', '--batch-size', type=int, help='Batch size')
    train_parser.add_argument('-lr', '--learning-rate', type=float, help='Learning rate')
    train_parser.add_argument('--embedding-dim', type=int, help='Embedding dimension')
    train_parser.add_argument('--num-filters', type=int, help='Number of filters')
    train_parser.add_argument('--filter-sizes', type=int, nargs='+', help='Filter sizes')
    train_parser.add_argument('--dropout', type=float, help='Dropout rate')
    train_parser.add_argument('--max-length', type=int, help='Max sequence length')
    train_parser.add_argument('--val-split', type=float, help='Validation split')
    train_parser.add_argument('--test-split', type=float, help='Test split')
    train_parser.add_argument('--patience', type=int, help='Early stopping patience')
    train_parser.add_argument('--skip-test', action='store_true', help='Skip test evaluation')
    train_parser.add_argument('--save-history', action='store_true', help='Save training history')

    # Predict command
    predict_parser = subparsers.add_parser('predict', help='Make predictions')
    predict_parser.add_argument('model', help='Model checkpoint path')
    predict_parser.add_argument('sequence', help='Comma-separated input sequence')
    predict_parser.add_argument('-m', '--mapping', help='Type mapping file')
    predict_parser.add_argument('-k', '--top-k', type=int, help='Number of predictions')
    predict_parser.add_argument('--json', action='store_true', help='Output as JSON')

    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate model')
    eval_parser.add_argument('model', help='Model checkpoint path')
    eval_parser.add_argument('test', help='Test sequences file')
    eval_parser.add_argument('-m', '--mapping', help='Type mapping file')

    # Export command
    export_parser = subparsers.add_parser('export', help='Export to ONNX')
    export_parser.add_argument('model', help='Model checkpoint path')
    export_parser.add_argument('output', help='Output ONNX file path')

    # Interactive command
    interactive_parser = subparsers.add_parser('interactive', help='Interactive prediction')
    interactive_parser.add_argument('model', help='Model checkpoint path')
    interactive_parser.add_argument('-m', '--mapping', help='Type mapping file')

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 0

    commands = {
        'train': cmd_train,
        'predict': cmd_predict,
        'evaluate': cmd_evaluate,
        'export': cmd_export,
        'interactive': cmd_interactive
    }

    return commands[args.command](args)


if __name__ == '__main__':
    exit(main())