# V2C-CBM: Vision-to-Concept Concept Bottleneck Models

A production-grade implementation of Concept Bottleneck Models that uses a Vision-to-Concept (V2C) tokenizer to map images → concepts → classes.

## Features

- **Multiple Encoders**: Support for CLIP, BioMedCLIP, and custom image encoders
- **Flexible CBM Architecture**: Configurable concept heads with grouped softmax support
- **Advanced Loss Functions**: KL divergence to priors, bimodal regularization, gamma entropy
- **Comprehensive Evaluation**: Concept-level and class-level metrics with reliability measures
- **Production Ready**: Hydra configs, mixed precision training, checkpointing

## Installation

```bash
git clone <repository>
cd v2c-cbm
pip install -e .
```

## Quick Start

### 1. Build Tokenizer

```bash
python scripts/build_tokenizer.py \
  --json data/class2concepts-flowers.json \
  --output data/artifacts/flowers
```

### 2. Train Model

```bash
python scripts/train.py \
  dataset=flowers \
  model=clip_vitl14 \
  epochs=50
```

### 3. Evaluate

```bash
python scripts/evaluate.py \
  checkpoint_path=checkpoints/best_model.pt \
  dataset=flowers
```

## Configuration

The system uses Hydra for configuration management. Key configs:

- `configs/default.yaml`: Base configuration
- `configs/dataset/`: Dataset-specific configs
- `configs/model/`: Model architecture configs
- `configs/loss/`: Loss function configs

## Architecture

```
V2C-CBM Model:
├── Image Encoder (CLIP/BioMedCLIP)
├── Concept Projector (dot product/MLP)
├── CBM Head (sigmoid/grouped softmax)
└── Classifier Head (linear/MLP)
```

## Supported Datasets

- Oxford Flowers (102 classes)
- Derm7pt (dermatology)
- WBCatt (white blood cells)
- PH2 (skin lesions)

## Key Components

### Loss Functions
- Class classification (CE)
- Concept supervision (BCE/grouped CE)
- KL divergence to class priors
- Bimodal regularization
- Gamma entropy regularization

### Evaluation Metrics
- Class: accuracy, F1, AUC
- Concept: per-concept F1, AUC
- Reliability: GER, FWQ

## Citation

```bibtex
@article{v2c_cbm_2024,
  title={V2C-CBM: Vision-to-Concept Concept Bottleneck Models},
  author={Salam, Abdus},
  year={2024}
}
```