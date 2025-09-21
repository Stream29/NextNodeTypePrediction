# Project Milestones

This project implements a Dify workflow node type prediction system with 7 milestones.

## Milestone Structure

Each milestone is implemented as a separate Python package under `src/`:

### Milestone 1: DSL Analysis (`src/milestone1/`)
- **Purpose**: Verify ability to load DSL files and analyze node relationships
- **Components**: DSL loader, graph analyzer, sequence extractor
- **CLI**: `python -m src.milestone1.cli`
- **Status**: ✅ Completed

### Milestone 2: Training Data Conversion (`src/milestone2/`)
- **Purpose**: Convert DSL files to training data sequences
- **Components**: Data converter, training dataset builder
- **CLI**: `python -m src.milestone2.cli`
- **Status**: ✅ Completed

### Milestone 3: Training Sample Processing (`src/milestone3_samples/`)
- **Purpose**: Process sequences into training samples (context -> target)
- **Components**: Sample processor, context-target pair generation
- **CLI**: `python -m src.milestone3_samples.cli`
- **Status**: ✅ Completed

### Milestone 4: Probability Encoding (`src/milestone4_probability/`)
- **Purpose**: Handle branching with probability distributions
- **Components**: Probability encoder, sample cleaning
- **CLI**: `python -m src.milestone4_probability.cli`
- **Status**: ✅ Completed

### Milestone 5: CNN Model (`src/milestone5_cnn/`)
- **Purpose**: Train CNN model for node type prediction
- **Components**: CNN architecture, trainer, predictor
- **CLI**: `python -m src.milestone5_cnn.cli`
- **Demo**: `uv run src/demos/demo_milestone5_cnn.py`
- **Status**: ✅ Completed

### Milestone 6: LSTM Model (`src/milestone6_lstm/`)
- **Purpose**: Train LSTM model for sequential prediction
- **Components**: LSTM architecture, trainer, predictor
- **CLI**: `python -m src.milestone6_lstm.cli`
- **Demo**: `uv run src/demos/demo_milestone6_lstm.py`
- **Status**: ✅ Completed

### Milestone 7: Transformer Model (`src/milestone7_transformer/`)
- **Purpose**: Train Transformer model with attention mechanism
- **Components**: Transformer architecture, trainer, predictor
- **CLI**: `python -m src.milestone7_transformer.cli`
- **Demo**: `uv run src/demos/demo_milestone7_transformer.py`
- **Status**: ✅ Completed

## Data Flow

```
DSL Files (reference/AiWorkflowActions/resources/Awesome-Dify-Workflow/DSL)
    ↓
[Milestone 1] Load & Analyze
    ↓
[Milestone 2] Convert to sequences
    ↓
[Milestone 3] Generate training samples
    ↓
[Milestone 4] Apply probability encoding
    ↓
[Milestone 5/6/7] Train models (CNN/LSTM/Transformer)
```

## Quick Start

### 1. Generate Training Data
```bash
# Convert DSL files to training data
uv run python -m src.milestone2.cli convert \
    reference/AiWorkflowActions/resources/Awesome-Dify-Workflow/DSL \
    resources/training_data/training_data.json

# Process into training samples
uv run python -m src.milestone3_samples.cli process \
    resources/training_data/training_data.json \
    --output resources/training_data/samples_m3.json

# Apply probability encoding
uv run python -m src.milestone4_probability.cli encode \
    resources/training_data/samples_m3.json \
    --output resources/training_data/probabilistic_m4.json
```

### 2. Train Models
```bash
# Train CNN (Milestone 5)
uv run src/demos/demo_milestone5_cnn.py

# Train LSTM (Milestone 6)
uv run src/demos/demo_milestone6_lstm.py

# Train Transformer (Milestone 7)
uv run src/demos/demo_milestone7_transformer.py
```

### 3. Make Predictions
```bash
# Using CNN
uv run python -m src.milestone5_cnn.cli predict \
    resources/models/cnn_demo.pth \
    --input-sequence "1,3,4"

# Using LSTM
uv run python -m src.milestone6_lstm.cli predict \
    resources/models/lstm_demo.pth \
    --input-sequence "1,3,4"

# Using Transformer
uv run python -m src.milestone7_transformer.cli predict \
    resources/models/transformer_demo.pth \
    --input-sequence "1,3,4"
```

## Model Performance

Based on limited training data (334 sequences from 45 DSL files):

| Model | Validation Accuracy | Parameters | Training Time |
|-------|-------------------|------------|---------------|
| CNN | ~40% | 266K | Fast |
| LSTM | ~61% | 601K | Moderate |
| Transformer | ~61% | 402K | Slow |

## File Organization

```
src/
├── milestone1/              # DSL analysis
├── milestone2/              # Data conversion
├── milestone3_samples/      # Sample processing
├── milestone4_probability/  # Probability encoding
├── milestone5_cnn/          # CNN model
├── milestone6_lstm/         # LSTM model
├── milestone7_transformer/  # Transformer model
├── demos/                   # Demo scripts
└── dsl_model/              # Shared DSL models

resources/
├── training_data/          # Training datasets
├── models/                 # Saved model checkpoints
└── exports/                # Exported models (ONNX)
```