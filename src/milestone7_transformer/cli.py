import argparse
import json
from pathlib import Path
from typing import List
import torch
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.milestone2.data_converter import TrainingDataset
from .trainer import TransformerTrainer
from .predictor import TransformerPredictor


def train_model(args):
    print(f"Loading training data from {args.data_file}")
    dataset = TrainingDataset()
    dataset.load(args.data_file)

    if not dataset.sequences:
        print("No training data found!")
        return

    print(f"Found {len(dataset.sequences)} sequences")
    print(f"Vocabulary size: {dataset.get_vocab_size()}")

    trainer = TransformerTrainer(
        vocab_size=dataset.get_vocab_size(),
        d_model=args.d_model,
        nhead=args.nhead,
        num_encoder_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        max_seq_length=args.max_seq_length,
        learning_rate=args.learning_rate
    )

    print("Preparing data loaders...")
    train_loader, val_loader = trainer.prepare_data(
        sequences=dataset.sequences,
        labels=dataset.labels,
        batch_size=args.batch_size,
        train_split=args.train_split,
        max_length=args.max_seq_length
    )

    print(f"Training on {len(train_loader.dataset)} samples")
    print(f"Validating on {len(val_loader.dataset)} samples")

    print(f"\nModel Configuration:")
    print(f"  d_model: {args.d_model}")
    print(f"  nhead: {args.nhead}")
    print(f"  num_layers: {args.num_layers}")
    print(f"  dim_feedforward: {args.dim_feedforward}")
    print(f"  Total parameters: {sum(p.numel() for p in trainer.model.parameters()):,}")

    print(f"\nStarting training for {args.epochs} epochs...")
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        early_stopping_patience=args.early_stopping
    )

    if args.save_model:
        model_path = Path(args.save_model)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(str(model_path))
        print(f"Model saved to {model_path}")

    if args.export_onnx:
        onnx_path = Path(args.export_onnx)
        trainer.export_onnx(str(onnx_path))
        print(f"ONNX model exported to {onnx_path}")


def predict(args):
    print(f"Loading model from {args.model_path}")
    predictor = TransformerPredictor(device=args.device)
    predictor.load_model(args.model_path)

    if args.mapper_path:
        predictor.load_type_mapper(args.mapper_path)

    if args.input_sequence:
        sequence = [int(x) for x in args.input_sequence.split(',')]
    elif args.input_file:
        with open(args.input_file, 'r') as f:
            data = json.load(f)
            sequence = data.get('sequence', [])
    else:
        print("No input sequence provided!")
        return

    print(f"Input sequence: {sequence}")

    predictions = predictor.predict_next_node_type(
        sequence=sequence,
        top_k=args.top_k,
        temperature=args.temperature
    )

    print(f"\nTop {args.top_k} predictions:")
    if predictor.type_mapper:
        named_preds = predictor.predict_with_names(
            sequence=sequence,
            top_k=args.top_k,
            temperature=args.temperature
        )
        for i, (node_type, prob) in enumerate(named_preds, 1):
            print(f"  {i}. {node_type}: {prob:.4f}")
    else:
        for i, (node_id, prob) in enumerate(predictions, 1):
            print(f"  {i}. Node {node_id}: {prob:.4f}")

    if args.output_file:
        output = {
            'input_sequence': sequence,
            'predictions': [
                {'node_id': nid, 'probability': prob}
                for nid, prob in predictions
            ]
        }
        if predictor.type_mapper:
            named = predictor.predict_with_names(sequence, args.top_k, args.temperature)
            output['named_predictions'] = [
                {'node_type': name, 'probability': prob}
                for name, prob in named
            ]

        with open(args.output_file, 'w') as f:
            json.dump(output, f, indent=2)
        print(f"Predictions saved to {args.output_file}")


def evaluate(args):
    print(f"Loading model from {args.model_path}")
    predictor = TransformerPredictor(device=args.device)
    predictor.load_model(args.model_path)

    if args.mapper_path:
        predictor.load_type_mapper(args.mapper_path)

    print(f"Loading test data from {args.test_data}")
    with open(args.test_data, 'r') as f:
        test_data = json.load(f)

    sequences = test_data.get('sequences', [])
    labels = test_data.get('labels', [])

    if not sequences or not labels:
        print("No test data found!")
        return

    print(f"Evaluating on {len(sequences)} test samples...")
    accuracy, type_accuracies = predictor.evaluate_accuracy(sequences, labels)

    print(f"\nOverall Accuracy: {accuracy:.4f}")

    if type_accuracies:
        print("\nPer-type Accuracies:")
        sorted_types = sorted(type_accuracies.items(), key=lambda x: x[1], reverse=True)
        for node_type, acc in sorted_types[:10]:
            print(f"  {node_type}: {acc:.4f}")

    if args.output_file:
        results = {
            'overall_accuracy': accuracy,
            'type_accuracies': type_accuracies,
            'test_samples': len(sequences)
        }
        with open(args.output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {args.output_file}")


def generate_sequence(args):
    print(f"Loading model from {args.model_path}")
    predictor = TransformerPredictor(device=args.device)
    predictor.load_model(args.model_path)

    if args.mapper_path:
        predictor.load_type_mapper(args.mapper_path)

    if args.start_sequence:
        initial = [int(x) for x in args.start_sequence.split(',')]
    else:
        initial = [1]

    print(f"Starting sequence: {initial}")

    generated = predictor.predict_sequence(
        initial_sequence=initial,
        max_length=args.max_length,
        temperature=args.temperature,
        stop_on_end=args.stop_on_end
    )

    print(f"\nGenerated sequence ({len(generated)} nodes):")
    print(f"IDs: {generated}")

    if predictor.type_mapper:
        node_types = [
            predictor.type_mapper.get(nid, f"unknown_{nid}")
            for nid in generated
        ]
        print(f"Types: {' -> '.join(node_types)}")

    if args.output_file:
        output = {
            'initial_sequence': initial,
            'generated_sequence': generated
        }
        if predictor.type_mapper:
            output['node_types'] = node_types

        with open(args.output_file, 'w') as f:
            json.dump(output, f, indent=2)
        print(f"Generated sequence saved to {args.output_file}")


def main():
    parser = argparse.ArgumentParser(description="Transformer Model CLI for Milestone 7")
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    train_parser = subparsers.add_parser('train', help='Train Transformer model')
    train_parser.add_argument('data_file', help='Path to training data JSON file')
    train_parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    train_parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    train_parser.add_argument('--d-model', type=int, default=256, help='Model dimension')
    train_parser.add_argument('--nhead', type=int, default=8, help='Number of attention heads')
    train_parser.add_argument('--num-layers', type=int, default=4, help='Number of encoder layers')
    train_parser.add_argument('--dim-feedforward', type=int, default=1024, help='Feedforward dimension')
    train_parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    train_parser.add_argument('--max-seq-length', type=int, default=50, help='Maximum sequence length')
    train_parser.add_argument('--learning-rate', type=float, default=0.0001, help='Learning rate')
    train_parser.add_argument('--train-split', type=float, default=0.8, help='Training data split')
    train_parser.add_argument('--early-stopping', type=int, default=5, help='Early stopping patience')
    train_parser.add_argument('--save-model', help='Path to save trained model')
    train_parser.add_argument('--export-onnx', help='Path to export ONNX model')

    predict_parser = subparsers.add_parser('predict', help='Predict next node type')
    predict_parser.add_argument('model_path', help='Path to trained model checkpoint')
    predict_parser.add_argument('--input-sequence', help='Comma-separated sequence of node IDs')
    predict_parser.add_argument('--input-file', help='JSON file with input sequence')
    predict_parser.add_argument('--mapper-path', help='Path to type mapper JSON')
    predict_parser.add_argument('--top-k', type=int, default=5, help='Number of top predictions')
    predict_parser.add_argument('--temperature', type=float, default=1.0, help='Sampling temperature')
    predict_parser.add_argument('--device', help='Device to use (cuda/cpu)')
    predict_parser.add_argument('--output-file', help='Save predictions to JSON file')

    eval_parser = subparsers.add_parser('evaluate', help='Evaluate model on test data')
    eval_parser.add_argument('model_path', help='Path to trained model')
    eval_parser.add_argument('test_data', help='Path to test data JSON')
    eval_parser.add_argument('--mapper-path', help='Path to type mapper JSON')
    eval_parser.add_argument('--device', help='Device to use (cuda/cpu)')
    eval_parser.add_argument('--output-file', help='Save results to JSON file')

    gen_parser = subparsers.add_parser('generate', help='Generate node sequence')
    gen_parser.add_argument('model_path', help='Path to trained model')
    gen_parser.add_argument('--start-sequence', help='Starting sequence (comma-separated IDs)')
    gen_parser.add_argument('--mapper-path', help='Path to type mapper JSON')
    gen_parser.add_argument('--max-length', type=int, default=20, help='Maximum sequence length')
    gen_parser.add_argument('--temperature', type=float, default=1.0, help='Sampling temperature')
    gen_parser.add_argument('--stop-on-end', action='store_true', help='Stop on END token')
    gen_parser.add_argument('--device', help='Device to use (cuda/cpu)')
    gen_parser.add_argument('--output-file', help='Save generated sequence to JSON')

    args = parser.parse_args()

    if args.command == 'train':
        train_model(args)
    elif args.command == 'predict':
        predict(args)
    elif args.command == 'evaluate':
        evaluate(args)
    elif args.command == 'generate':
        generate_sequence(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()