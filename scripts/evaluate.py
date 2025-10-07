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

    # Create model
    model = create_v2c_cbm_from_config(cfg)

    # Load checkpoint
    if cfg.get("checkpoint_path"):
        load_checkpoint(cfg.checkpoint_path, model, device=cfg.get("device", "cpu"))
        logger.info(f"Loaded checkpoint from {cfg.checkpoint_path}")

    # Create dataloaders
    dataloaders = create_dataloaders_from_config(
        config=cfg.dataset,
        dataset_root=cfg.dataset.root
    )

    # Create evaluator
    evaluator = CBMEvaluator(model, device=cfg.get("device", "cuda"))

    # Evaluate on test set
    test_metrics = evaluator.evaluate(dataloaders["test"])

    logger.info("Test Results:")
    for metric, value in test_metrics.items():
        logger.info(f"{metric}: {value:.4f}")


if __name__ == "__main__":
    main()