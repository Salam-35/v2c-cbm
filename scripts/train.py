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
from v2c_cbm.data.loader import get_concept_statistics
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

    # Load concept text embeddings if available
    if hasattr(tokenizer, 'concept_text_emb') and tokenizer.concept_text_emb is not None:
        logger.info(f"✓ Loading concept text embeddings: {tokenizer.concept_text_emb.shape}")
        # Save path to temp file for model loading
        import tempfile
        temp_emb_path = os.path.join(cfg.get("artifacts_dir", "./data/artifacts"), "concept_text_emb.npy")
        cfg.concept_text_emb_path = temp_emb_path
        logger.info(f"✓ Using semantic concept embeddings from CLIP")
    else:
        logger.warning("⚠ No concept text embeddings found - model will use learned prototypes")

    OmegaConf.set_struct(cfg, True)

    # Create model
    model = create_v2c_cbm_from_config(cfg)
    logger.info(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")

    # Derive and inject class weights and concept pos_weight from training data
    try:
        train_ds = dataloaders["train"].dataset
        # Compute class weights (inverse frequency, normalized to mean=1)
        class_indices = list(train_ds.class_labels.values())
        num_classes = cfg.dataset.num_classes
        counts = [0] * num_classes
        for idx in class_indices:
            if 0 <= idx < num_classes:
                counts[idx] += 1
        counts = [c if c > 0 else 1 for c in counts]
        inv = [1.0 / c for c in counts]
        mean_inv = sum(inv) / len(inv)
        class_weights = [w / mean_inv for w in inv]

        # Compute concept pos_weight from training stats if concept labels exist
        concept_pos_weight = None
        stats = get_concept_statistics(dataloaders["train"])
        if stats:
            # stats has per-concept dicts; assemble positive rates in index order
            num_concepts = cfg.dataset.num_concepts
            pos_rates = [0.01] * num_concepts
            for k in range(num_concepts):
                d = stats.get(f"concept_{k}")
                if d is not None:
                    pos_rates[k] = max(1e-3, min(1.0 - 1e-3, float(d.get("positive_rate", 0.01))))
            # pos_weight = Nneg/Npos ≈ (1-p)/p
            concept_pos_weight = [float((1.0 - p) / p) for p in pos_rates]

        # Inject into cfg.loss
        from omegaconf import OmegaConf
        OmegaConf.set_struct(cfg, False)
        if "loss" not in cfg:
            cfg["loss"] = {}
        cfg.loss["class_weights"] = class_weights
        if concept_pos_weight is not None:
            cfg.loss["concept_pos_weight"] = concept_pos_weight
        # Prefer standard CE with weights; focal remains optional via config
        if "ce_type" not in cfg.loss:
            cfg.loss["ce_type"] = "ce"
        OmegaConf.set_struct(cfg, True)
    except Exception as e:
        logger.warning(f"Failed to compute data-driven weights: {e}")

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
