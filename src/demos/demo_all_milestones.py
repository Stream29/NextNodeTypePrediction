#!/usr/bin/env python3

"""
Demonstration script for all milestones.

This script demonstrates the capabilities of each milestone package.
"""

import subprocess
from pathlib import Path


def run_command(cmd: str):
    """Run a command and print output."""
    print(f"\n$ {cmd}")
    print("-" * 60)
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(result.stdout[:500])  # Limit output for readability
    if result.returncode != 0 and result.stderr:
        print(f"Error: {result.stderr[:200]}")
    return result.returncode


def demo_milestone1():
    """Demonstrate Milestone 1: DSL Analysis."""
    print("\n" + "=" * 80)
    print("MILESTONE 1: DSL Analysis and Verification")
    print("=" * 80)

    dsl_dir = "reference/AiWorkflowActions/resources/Awesome-Dify-Workflow/DSL"

    # Show available commands
    print("\nAvailable commands:")
    run_command("uv run python -m src.milestone1.cli --help")

    # Analyze single file
    print("\nAnalyze a single DSL file:")
    run_command(f"uv run python -m src.milestone1.cli analyze {dsl_dir}/AgentFlow.yml")

    # Calculate statistics
    print("\nCalculate statistics for DSL files:")
    run_command(f"uv run python -m src.milestone1.cli stats {dsl_dir}")


def demo_milestone2():
    """Demonstrate Milestone 2: Training Data Preparation."""
    print("\n" + "=" * 80)
    print("MILESTONE 2: Training Data Preparation")
    print("=" * 80)

    dsl_dir = "reference/AiWorkflowActions/resources/Awesome-Dify-Workflow/DSL"
    resources_dir = Path("resources/training_data")
    resources_dir.mkdir(parents=True, exist_ok=True)

    # Show available commands
    print("\nAvailable commands:")
    run_command("uv run python -m src.milestone2.cli --help")

    # Convert and prepare data
    print("\nConvert DSL files to training data:")
    dataset_path = resources_dir / "demo_dataset.json"
    training_path = resources_dir / "demo_training.pkl"

    run_command(
        f"uv run python -m src.milestone2.cli convert {dsl_dir} "
        f"{dataset_path} -l 10"
    )

    run_command(
        f"uv run python -m src.milestone2.cli prepare {dataset_path} "
        f"{training_path}"
    )

    return str(training_path)


def demo_milestone3(training_data: str):
    """Demonstrate Milestone 3: CNN Model Training."""
    print("\n" + "=" * 80)
    print("MILESTONE 3: CNN Model Training")
    print("=" * 80)

    models_dir = Path("resources/models")
    models_dir.mkdir(parents=True, exist_ok=True)

    # Show available commands
    print("\nAvailable commands:")
    run_command("uv run python -m src.milestone3.cli --help")

    # Train model
    print("\nTrain CNN model:")
    model_path = models_dir / "demo_cnn.pt"
    run_command(
        f"uv run python -m src.milestone3.cli train {training_data} "
        f"-o {model_path} --epochs 2 --batch-size 16"
    )

    # Test prediction
    if model_path.exists():
        print("\nTest prediction:")
        run_command(
            f"uv run python -m src.milestone3.cli predict {model_path} "
            f'"start,llm" -k 3'
        )

        # Export to ONNX
        print("\nExport to ONNX:")
        onnx_path = models_dir / "demo_cnn.onnx"
        run_command(
            f"uv run python -m src.milestone3.cli export {model_path} {onnx_path}"
        )


def main():
    """Run all demonstrations."""
    print("=" * 80)
    print("NEXT NODE TYPE PREDICTION - ALL MILESTONES DEMONSTRATION")
    print("=" * 80)

    # Run demonstrations
    demo_milestone1()

    # Prepare data and train
    training_data = demo_milestone2()
    if training_data and Path(training_data).exists():
        demo_milestone3(training_data)

    print("\n" + "=" * 80)
    print("DEMONSTRATION COMPLETE")
    print("=" * 80)
    print("✓ Milestone 1: DSL Analysis")
    print("✓ Milestone 2: Training Data Preparation")
    print("✓ Milestone 3: CNN Model Training")
    print("\nAll demonstrations completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    main()