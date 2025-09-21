#!/usr/bin/env python3

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

import json
import torch
from src.milestone2.data_converter import TrainingDataset
from src.milestone7_transformer.trainer import TransformerTrainer
from src.milestone7_transformer.predictor import TransformerPredictor


def main():
    print("=== Milestone 7: Transformer Model Demo ===\n")

    data_file = "resources/training_data/training_data.json"

    if not Path(data_file).exists():
        print(f"Training data not found at {data_file}")
        print("Please run milestone2 demo first to generate training data.")
        return

    print("1. Loading training data...")
    dataset = TrainingDataset()
    dataset.load(data_file)
    print(f"   Loaded {len(dataset.sequences)} sequences")
    print(f"   Vocabulary size: {dataset.get_vocab_size()}")

    print("\n2. Creating Transformer model...")
    trainer = TransformerTrainer(
        vocab_size=dataset.get_vocab_size(),
        d_model=128,
        nhead=4,
        num_encoder_layers=2,
        dim_feedforward=512,
        dropout=0.1,
        max_seq_length=50,
        learning_rate=0.0001
    )

    model_info = {
        "architecture": "Transformer",
        "d_model": 128,
        "nhead": 4,
        "num_encoder_layers": 2,
        "dim_feedforward": 512,
        "total_params": sum(p.numel() for p in trainer.model.parameters())
    }
    print(f"   Model architecture: {model_info['architecture']}")
    print(f"   d_model: {model_info['d_model']}, nhead: {model_info['nhead']}")
    print(f"   Total parameters: {model_info['total_params']:,}")

    print("\n3. Preparing data loaders...")
    train_loader, val_loader = trainer.prepare_data(
        sequences=dataset.sequences,
        labels=dataset.labels,
        batch_size=16,
        train_split=0.8,
        max_length=30
    )
    print(f"   Training samples: {len(train_loader.dataset)}")
    print(f"   Validation samples: {len(val_loader.dataset)}")

    print("\n4. Training Transformer model...")
    print("   Training for 3 epochs (demo)...")
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=3,
        early_stopping_patience=5
    )

    print("\n5. Saving model checkpoint...")
    model_path = "resources/models/transformer_demo.pth"
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    trainer.save_checkpoint(model_path)

    print("\n6. Testing prediction...")
    predictor = TransformerPredictor()
    predictor.load_model(model_path)
    predictor.type_mapper = {v: k for k, v in dataset.type_mapper.node_type_to_id.items()}

    if dataset.sequences:
        # Find a non-empty sequence for testing
        test_seq = None
        for seq in dataset.sequences:
            if len(seq) > 3 and any(x != 0 for x in seq):
                test_seq = seq[:5]
                break

        if not test_seq or all(x == 0 for x in test_seq):
            test_seq = [1, 3, 4]  # fallback sequence

        print(f"   Test sequence: {test_seq}")

        predictions = predictor.predict_next_node_type(test_seq, top_k=3)
        print("   Top 3 predictions:")
        for i, (node_id, prob) in enumerate(predictions, 1):
            node_type = predictor.type_mapper.get(node_id, f"unknown_{node_id}")
            print(f"     {i}. {node_type}: {prob:.4f}")

    print("\n7. Generating a sequence...")
    generated = predictor.predict_sequence(
        initial_sequence=[1],
        max_length=10,
        temperature=0.8,
        stop_on_end=True
    )
    print(f"   Generated sequence IDs: {generated}")

    if predictor.type_mapper:
        node_types = [
            predictor.type_mapper.get(nid, f"unknown_{nid}")
            for nid in generated
        ]
        print(f"   Generated types: {' -> '.join(node_types[:5])}...")

    print("\n8. Skipping ONNX export (compatibility issues with Transformer architecture)...")

    print("\n=== Demo Complete ===")
    print(f"Model saved to: {model_path}")

    summary = {
        "model_type": "Transformer",
        "training_samples": len(train_loader.dataset),
        "validation_samples": len(val_loader.dataset),
        "final_train_loss": trainer.train_losses[-1] if trainer.train_losses else None,
        "final_val_loss": trainer.val_losses[-1] if trainer.val_losses else None,
        "final_val_accuracy": trainer.val_accuracies[-1] if trainer.val_accuracies else None,
        "model_config": model_info,
        "model_path": model_path
    }

    summary_path = "resources/exports/transformer_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()