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
    artifacts_dir = cfg.get("artifacts_dir", "./data/artifacts")
    if os.path.exists(artifacts_dir):
        tokenizer.load_artifacts(artifacts_dir)
    else:
        logger.warning(f"Artifacts dir not found at {artifacts_dir}. Proceeding without tokenizer artifacts.")

    # Infer num_classes from training dataset if not provided
    try:
        train_ds = dataloaders["train"].dataset
        inferred_num_classes = len(set(train_ds.class_labels.values()))
    except Exception:
        inferred_num_classes = None

    # Update cfg with derived sizes (temporarily disable struct mode)
    from omegaconf import OmegaConf
    OmegaConf.set_struct(cfg, False)

    if getattr(cfg, 'num_classes', None) in (None, 0) and inferred_num_classes:
        cfg.num_classes = inferred_num_classes
    if getattr(cfg, 'dataset', None) is not None:
        if getattr(cfg.dataset, 'num_classes', None) in (None, 0) and inferred_num_classes:
            cfg.dataset.num_classes = inferred_num_classes

    if getattr(cfg, 'num_concepts', None) in (None, 0) and getattr(tokenizer, 'concepts_raw', None) is not None:
        cfg.num_concepts = int(len(tokenizer.concepts_raw))
    if getattr(cfg, 'dataset', None) is not None and getattr(cfg.dataset, 'num_concepts', None) in (None, 0):
        if getattr(tokenizer, 'concepts_raw', None) is not None:
            cfg.dataset.num_concepts = int(len(tokenizer.concepts_raw))

    OmegaConf.set_struct(cfg, True)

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

    # If available, attach human-readable class names for classwise reports
    try:
        if hasattr(tokenizer, "cls_names") and tokenizer.cls_names is not None:
            trainer.set_class_names([str(x) for x in tokenizer.cls_names])
    except Exception:
        pass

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
