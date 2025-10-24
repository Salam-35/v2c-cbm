"""Evaluation script for V2C-CBM."""

import argparse
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import hydra
from omegaconf import DictConfig

from v2c_cbm.models.cbm import create_v2c_cbm_from_config
from v2c_cbm.evaluation.evaluator import CBMEvaluator
from v2c_cbm.data.loader import create_dataloaders_from_config
from v2c_cbm.utils.checkpoint import load_checkpoint
from v2c_cbm.utils.logging import setup_logger


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    """Main evaluation function."""
    logger = setup_logger()

    # Create dataloaders first so we can infer num_classes
    dataloaders = create_dataloaders_from_config(
        config=cfg.dataset,
        dataset_root=cfg.dataset.root
    )

    # Infer num_classes from dataset if needed
    try:
        any_split = 'test' if 'test' in dataloaders else 'val' if 'val' in dataloaders else 'train'
        ds = dataloaders[any_split].dataset
        inferred_num_classes = len(set(ds.class_labels.values()))
    except Exception:
        inferred_num_classes = None

    if getattr(cfg, 'num_classes', None) in (None, 0) and inferred_num_classes:
        cfg.num_classes = inferred_num_classes
    if getattr(cfg, 'dataset', None) is not None:
        if getattr(cfg.dataset, 'num_classes', None) in (None, 0) and inferred_num_classes:
            cfg.dataset.num_classes = inferred_num_classes

    # Create model
    model = create_v2c_cbm_from_config(cfg)

    # Load checkpoint
    if cfg.get("checkpoint_path"):
        load_checkpoint(cfg.checkpoint_path, model, device=cfg.get("device", "cpu"))
        logger.info(f"Loaded checkpoint from {cfg.checkpoint_path}")

    # Create evaluator
    evaluator = CBMEvaluator(model, device=cfg.get("device", "cuda"))

    # Evaluate on test set
    test_metrics = evaluator.evaluate(dataloaders["test"])

    logger.info("Test Results:")
    for metric, value in test_metrics.items():
        logger.info(f"{metric}: {value:.4f}")


if __name__ == "__main__":
    main()
