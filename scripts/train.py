"""Training script for V2C-CBM."""

import argparse
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import hydra
from omegaconf import DictConfig

from v2c_cbm.models.cbm import create_v2c_cbm_from_config
from v2c_cbm.training.losses import create_loss_function
from v2c_cbm.training.optimizer import create_optimizer_and_scheduler
from v2c_cbm.training.trainer import create_trainer_from_config
from v2c_cbm.data.loader import create_dataloaders_from_config
from v2c_cbm.tokenizer.v2c import create_tokenizer_from_config
from v2c_cbm.utils.seed import set_seed
from v2c_cbm.utils.logging import setup_logger


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    """Main training function."""
    # Set seed
    set_seed(cfg.get("seed", 42))

    # Setup logging
    logger = setup_logger(
        log_file=os.path.join(cfg.get("save_dir", "./outputs"), "train.log")
    )
    logger.info("Starting V2C-CBM training")

    # Create dataloaders
    dataloaders = create_dataloaders_from_config(
        config=cfg.dataset,
        dataset_root=cfg.dataset.root
    )

    # Create tokenizer and load artifacts
    tokenizer = create_tokenizer_from_config(cfg)
    if os.path.exists(cfg.get("artifacts_dir", "./data/artifacts")):
        tokenizer.load_artifacts(cfg.artifacts_dir)

    # Create model
    model = create_v2c_cbm_from_config(cfg)
    logger.info(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")

    # Create loss function
    loss_function = create_loss_function(cfg)

    # Create optimizer and scheduler
    optimizer, scheduler = create_optimizer_and_scheduler(model, cfg)

    # Create trainer
    trainer = create_trainer_from_config(
        model=model,
        loss_function=loss_function,
        optimizer=optimizer,
        scheduler=scheduler,
        config=cfg
    )

    # Load concept priors if available
    concept_priors = None
    if hasattr(tokenizer, "concept_priors") and tokenizer.concept_priors is not None:
        concept_priors = torch.from_numpy(tokenizer.concept_priors).float()

    # Train
    history = trainer.train(
        train_loader=dataloaders["train"],
        val_loader=dataloaders.get("val"),
        test_loader=dataloaders.get("test"),
        epochs=cfg.get("epochs", 100),
        concept_priors=concept_priors
    )

    logger.info("Training completed successfully")


if __name__ == "__main__":
    main()