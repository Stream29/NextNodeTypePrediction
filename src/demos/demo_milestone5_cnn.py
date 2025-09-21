#!/usr/bin/env python3

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

import json
import torch
from src.milestone2.data_converter import TrainingDataset
from src.milestone5_cnn.trainer import CNNTrainer
from src.milestone5_cnn.predictor import CNNPredictor


def main():
    print("=== Milestone 5: CNN Model Demo ===\n")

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

    print("\n2. Creating CNN model...")
    trainer = CNNTrainer(
        vocab_size=dataset.get_vocab_size(),
        embedding_dim=64,
        num_filters=100,
        filter_sizes=[3, 4, 5],
        dropout=0.5,
        learning_rate=0.001
    )

    model_info = {
        "architecture": "CNN",
        "embedding_dim": 64,
        "num_filters": 100,
        "filter_sizes": [3, 4, 5],
        "total_params": sum(p.numel() for p in trainer.model.parameters())
    }
    print(f"   Model architecture: {model_info['architecture']}")
    print(f"   Total parameters: {model_info['total_params']:,}")

    print("\n3. Preparing data loaders...")
    train_loader, val_loader = trainer.prepare_data(
        sequences=dataset.sequences,
        labels=dataset.labels,
        batch_size=32,
        train_split=0.8
    )
    print(f"   Training samples: {len(train_loader.dataset)}")
    print(f"   Validation samples: {len(val_loader.dataset)}")

    print("\n4. Training CNN model...")
    print("   Training for 3 epochs (demo)...")
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=3
    )

    print("\n5. Saving model checkpoint...")
    model_path = "resources/models/cnn_demo.pth"
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    trainer.save_checkpoint(model_path)

    print("\n6. Testing prediction...")
    predictor = CNNPredictor()
    predictor.load_model(model_path)
    predictor.type_mapper = {v: k for k, v in dataset.type_mapper.node_type_to_id.items()}

    if dataset.sequences:
        test_seq = dataset.sequences[0][:5] if len(dataset.sequences[0]) >= 5 else dataset.sequences[0]
        print(f"   Test sequence: {test_seq}")

        predictions = predictor.predict_next_node_type(test_seq, top_k=3)
        print("   Top 3 predictions:")
        for i, (node_id, prob) in enumerate(predictions, 1):
            node_type = predictor.type_mapper.get(node_id, f"unknown_{node_id}")
            print(f"     {i}. {node_type}: {prob:.4f}")

    print("\n7. Exporting to ONNX...")
    onnx_path = "resources/exports/cnn_demo.onnx"
    Path(onnx_path).parent.mkdir(parents=True, exist_ok=True)
    trainer.export_onnx(onnx_path)

    print("\n=== Demo Complete ===")
    print(f"Model saved to: {model_path}")
    print(f"ONNX exported to: {onnx_path}")

    summary = {
        "model_type": "CNN",
        "training_samples": len(train_loader.dataset),
        "validation_samples": len(val_loader.dataset),
        "final_train_loss": trainer.train_losses[-1] if trainer.train_losses else None,
        "final_val_loss": trainer.val_losses[-1] if trainer.val_losses else None,
        "final_val_accuracy": trainer.val_accuracies[-1] if trainer.val_accuracies else None,
        "model_path": model_path,
        "onnx_path": onnx_path
    }

    summary_path = "resources/exports/cnn_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()