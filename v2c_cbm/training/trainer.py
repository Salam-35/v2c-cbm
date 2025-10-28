"""Training loop implementation for V2C-CBM."""

import os
import time
from typing import Dict, List, Optional, Union, Tuple, Any
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
try:
    from tqdm.auto import tqdm as _tqdm_auto
except Exception:  # pragma: no cover - tqdm optional
    _tqdm_auto = None
import logging
from collections import defaultdict

from .losses import CBMLossFunction
from .optimizer import get_learning_rate
from ..evaluation.metrics import compute_metrics


class CBMTrainer:
    """Trainer for V2C-CBM models."""

    def __init__(
        self,
        model: nn.Module,
        loss_function: CBMLossFunction,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Union[torch.optim.lr_scheduler._LRScheduler, Any]] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        mixed_precision: bool = True,
        gradient_clip_norm: Optional[float] = None,
        accumulation_steps: int = 1,
        checkpoint_dir: str = "./checkpoints",
        log_interval: int = 10,
        eval_interval: int = 1,
        save_best_only: bool = True,
        checkpoint_interval: int = 5,
        early_stopping_patience: int = 20,
        early_stopping_metric: str = "class_accuracy",
        use_tqdm: bool = True,
        log_classwise: bool = False,
        logger: Optional[logging.Logger] = None
    ):
        """
        Args:
            model: V2C-CBM model
            loss_function: Loss function
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            device: Device for training
            mixed_precision: Whether to use mixed precision training
            gradient_clip_norm: Gradient clipping norm
            accumulation_steps: Gradient accumulation steps
            checkpoint_dir: Directory to save checkpoints
            log_interval: Logging interval (steps)
            eval_interval: Evaluation interval (epochs)
            save_best_only: Whether to save only best checkpoints
            checkpoint_interval: Save checkpoint every N epochs (default: 5)
            early_stopping_patience: Early stopping patience
            early_stopping_metric: Metric for early stopping
            logger: Logger instance
        """
        self.model = model
        self.loss_function = loss_function
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.mixed_precision = mixed_precision
        self.gradient_clip_norm = gradient_clip_norm
        self.accumulation_steps = accumulation_steps
        self.checkpoint_dir = checkpoint_dir
        self.log_interval = log_interval
        self.eval_interval = eval_interval
        self.save_best_only = save_best_only
        self.checkpoint_interval = checkpoint_interval
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_metric = early_stopping_metric
        self.logger = logger or logging.getLogger(__name__)
        # tqdm support
        self._tqdm = _tqdm_auto
        self.use_tqdm = bool(use_tqdm and (self._tqdm is not None))
        self.log_classwise = log_classwise
        self.class_names: Optional[List[str]] = None

        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_metrics = {}
        self.early_stopping_counter = 0

        # Mixed precision scaler
        if self.mixed_precision:
            # Use new torch.amp API
            self.scaler = GradScaler('cuda')

        # Move model to device
        self.model = self.model.to(self.device)

        # Create checkpoint directory
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        # Training history
        self.train_history = defaultdict(list)
        self.val_history = defaultdict(list)

    def train_epoch(
        self,
        train_loader: DataLoader,
        concept_priors: Optional[torch.Tensor] = None
    ) -> Dict[str, float]:
        """
        Train for one epoch.

        Args:
            train_loader: Training data loader
            concept_priors: Concept priors for KL loss

        Returns:
            Dictionary with training metrics
        """
        self.model.train()
        epoch_metrics = defaultdict(list)

        pbar = None
        if self.use_tqdm:
            total_batches = len(train_loader) if hasattr(train_loader, "__len__") else None
            pbar = self._tqdm(total=total_batches,
                              desc=f"Train Epoch {self.current_epoch}",
                              dynamic_ncols=True,
                              leave=False)

        for batch_idx, batch in enumerate(train_loader):
            # Move batch to device
            batch = self._move_batch_to_device(batch)

            # Forward pass
            if self.mixed_precision:
                with autocast('cuda'):
                    loss_dict = self._compute_loss(batch, concept_priors)
            else:
                loss_dict = self._compute_loss(batch, concept_priors)

            # Backward pass
            loss = loss_dict["total_loss"] / self.accumulation_steps

            if self.mixed_precision:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            # Accumulation step
            if (batch_idx + 1) % self.accumulation_steps == 0:
                # Gradient clipping
                if self.gradient_clip_norm is not None:
                    if self.mixed_precision:
                        self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.gradient_clip_norm
                    )

                # Optimizer step
                if self.mixed_precision:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()

                self.optimizer.zero_grad()
                self.global_step += 1

            # Log metrics
            for key, value in loss_dict.items():
                epoch_metrics[key].append(value.item() if torch.is_tensor(value) else value)

            # Periodic progress update/logging
            if self.use_tqdm:
                # Lightweight live metrics on the bar
                if batch_idx % self.log_interval == 0:
                    lr = get_learning_rate(self.optimizer)
                    pbar.set_postfix({
                        "loss": f"{loss_dict['total_loss']:.4f}",
                        "lr": f"{lr:.2e}"
                    })
                if pbar is not None:
                    pbar.update(1)
            else:
                if batch_idx % self.log_interval == 0:
                    self._log_training_step(batch_idx, len(train_loader), loss_dict)

        # Close progress bar if used
        if pbar is not None:
            pbar.close()

        # Compute epoch averages
        epoch_metrics = {key: np.mean(values) for key, values in epoch_metrics.items()}
        epoch_metrics["lr"] = get_learning_rate(self.optimizer)

        return epoch_metrics

    def evaluate(
        self,
        eval_loader: DataLoader,
        concept_priors: Optional[torch.Tensor] = None,
        return_predictions: bool = False
    ) -> Dict[str, Union[float, Dict]]:
        """
        Evaluate model.

        Args:
            eval_loader: Evaluation data loader
            concept_priors: Concept priors
            return_predictions: Whether to return predictions

        Returns:
            Dictionary with evaluation metrics
        """
        self.model.eval()
        all_predictions = defaultdict(list)
        all_targets = defaultdict(list)
        loss_metrics = defaultdict(list)

        pbar = None
        if self.use_tqdm:
            total_batches = len(eval_loader) if hasattr(eval_loader, "__len__") else None
            pbar = self._tqdm(total=total_batches,
                              desc="Evaluating",
                              dynamic_ncols=True,
                              leave=False)

        with torch.no_grad():
            for batch in eval_loader:
                batch = self._move_batch_to_device(batch)

                # Forward pass
                model_output = self.model(
                    batch["image"],
                    concept_mask=batch.get("concept_mask"),
                    return_aux=True
                )

                # Compute loss
                loss_dict = self._compute_loss(batch, concept_priors, model_output)
                for key, value in loss_dict.items():
                    loss_metrics[key].append(value.item() if torch.is_tensor(value) else value)

                # Collect predictions and targets
                all_predictions["class_probs"].append(model_output["class_probs"].cpu())
                all_predictions["concept_probs"].append(model_output["concept_probs"].cpu())
                all_targets["class_labels"].append(batch["class_labels"].cpu())

                if batch.get("concept_labels") is not None:
                    all_targets["concept_labels"].append(batch["concept_labels"].cpu())
                    if batch.get("concept_mask") is not None:
                        all_targets["concept_mask"].append(batch["concept_mask"].cpu())

                if pbar is not None:
                    pbar.update(1)

        if pbar is not None:
            pbar.close()

        # Concatenate all predictions and targets
        predictions = {}
        targets = {}

        for key, values in all_predictions.items():
            predictions[key] = torch.cat(values, dim=0)

        for key, values in all_targets.items():
            targets[key] = torch.cat(values, dim=0)

        # Compute metrics
        metrics = compute_metrics(predictions, targets)

        # Add loss metrics
        for key, values in loss_metrics.items():
            metrics[f"loss_{key}"] = np.mean(values)

        if return_predictions:
            return metrics, predictions, targets
        else:
            return metrics

    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        test_loader: Optional[DataLoader] = None,
        epochs: int = 100,
        concept_priors: Optional[torch.Tensor] = None,
        resume_from: Optional[str] = None
    ) -> Dict[str, List]:
        """
        Full training loop.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            test_loader: Test data loader
            epochs: Number of epochs
            concept_priors: Concept priors
            resume_from: Path to checkpoint to resume from

        Returns:
            Training history
        """
        # Resume from checkpoint if specified
        if resume_from:
            self.load_checkpoint(resume_from)

        self.logger.info(f"Starting training for {epochs} epochs")
        self.logger.info(f"Model has {sum(p.numel() for p in self.model.parameters())} parameters")

        start_time = time.time()

        for epoch in range(self.current_epoch, epochs):
            self.current_epoch = epoch
            epoch_start_time = time.time()

            # Training
            train_metrics = self.train_epoch(train_loader, concept_priors)
            self.train_history.update({f"train_{k}": self.train_history[f"train_{k}"] + [v]
                                     for k, v in train_metrics.items()})

            # Learning rate scheduling
            if self.scheduler is not None:
                if hasattr(self.scheduler, 'step'):
                    if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                        # ReduceLROnPlateau needs a metric
                        if val_loader is not None:
                            val_metrics = self.evaluate(val_loader, concept_priors)
                            self.scheduler.step(val_metrics.get("loss_total_loss", 0))
                    else:
                        self.scheduler.step()

            # Validation
            val_metrics = None
            if val_loader is not None and epoch % self.eval_interval == 0:
                if self.log_classwise:
                    eval_result = self.evaluate(val_loader, concept_priors, return_predictions=True)
                    if isinstance(eval_result, tuple):
                        val_metrics, val_predictions, val_targets = eval_result
                    else:  # safety fallback
                        val_metrics = eval_result
                        val_predictions, val_targets = None, None
                else:
                    val_metrics = self.evaluate(val_loader, concept_priors)
                self.val_history.update({f"val_{k}": self.val_history[f"val_{k}"] + [v]
                                       for k, v in val_metrics.items()})

                # Check for best model
                self._update_best_metrics(val_metrics)

                # Early stopping
                if self._should_early_stop(val_metrics):
                    self.logger.info(f"Early stopping at epoch {epoch}")
                    break

            # Save checkpoint
            if val_metrics is not None:
                self._save_checkpoint(epoch, val_metrics)

            # Logging
            epoch_time = time.time() - epoch_start_time
            self._log_epoch(epoch, train_metrics, val_metrics, epoch_time,
                            val_predictions if self.log_classwise else None,
                            val_targets if self.log_classwise else None)

        # Final test evaluation
        if test_loader is not None:
            self.logger.info("Final test evaluation...")
            test_metrics = self.evaluate(test_loader, concept_priors)
            self.logger.info(f"Test metrics: {test_metrics}")

        total_time = time.time() - start_time
        self.logger.info(f"Training completed in {total_time:.2f} seconds")

        return {**self.train_history, **self.val_history}

    def _compute_loss(
        self,
        batch: Dict[str, torch.Tensor],
        concept_priors: Optional[torch.Tensor],
        model_output: Optional[Dict[str, torch.Tensor]] = None
    ) -> Dict[str, torch.Tensor]:
        """Compute loss for a batch."""
        if model_output is None:
            model_output = self.model(
                batch["image"],
                concept_mask=batch.get("concept_mask"),
                return_aux=True
            )

        targets = {
            "class_labels": batch["class_labels"],
            "concept_labels": batch.get("concept_labels"),
            "concept_mask": batch.get("concept_mask")
        }

        return self.loss_function(
            model_output,
            targets,
            priors=concept_priors,
            return_components=True
        )

    def _move_batch_to_device(self, batch: Dict) -> Dict:
        """Move batch to device."""
        device_batch = {}
        for key, value in batch.items():
            if torch.is_tensor(value):
                device_batch[key] = value.to(self.device)
            else:
                device_batch[key] = value
        return device_batch

    def _update_best_metrics(self, val_metrics: Dict[str, float]):
        """Update best metrics and early stopping counter."""
        metric_value = val_metrics.get(self.early_stopping_metric)
        if metric_value is None:
            return

        if not self.best_metrics or metric_value > self.best_metrics.get(self.early_stopping_metric, -float('inf')):
            self.best_metrics = val_metrics.copy()
            self.early_stopping_counter = 0
        else:
            self.early_stopping_counter += 1

    def _should_early_stop(self, val_metrics: Dict[str, float]) -> bool:
        """Check if early stopping criteria is met."""
        return self.early_stopping_counter >= self.early_stopping_patience

    def _save_checkpoint(self, epoch: int, val_metrics: Dict[str, float]):
        """Save model checkpoint."""
        # Save scheduler state dict if available
        scheduler_state = None
        if self.scheduler is not None:
            if hasattr(self.scheduler, 'state_dict'):
                scheduler_state = self.scheduler.state_dict()

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': scheduler_state,
            'val_metrics': val_metrics,
            'best_metrics': self.best_metrics,
            'global_step': self.global_step,
            'early_stopping_counter': self.early_stopping_counter
        }

        if self.mixed_precision:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()

        # Save periodic checkpoint every N epochs
        if epoch % self.checkpoint_interval == 0:
            checkpoint_path = os.path.join(self.checkpoint_dir, f"checkpoint_epoch_{epoch}.pt")
            torch.save(checkpoint, checkpoint_path)
            self.logger.info(f"Saved checkpoint at epoch {epoch}")

        # Save regular checkpoint (if not save_best_only)
        if not self.save_best_only and epoch % self.checkpoint_interval != 0:
            checkpoint_path = os.path.join(self.checkpoint_dir, f"checkpoint_epoch_{epoch}.pt")
            torch.save(checkpoint, checkpoint_path)

        # Save best checkpoint
        metric_value = val_metrics.get(self.early_stopping_metric)
        if metric_value is not None and self.early_stopping_counter == 0:
            best_path = os.path.join(self.checkpoint_dir, "best_model.pt")
            torch.save(checkpoint, best_path)
            self.logger.info(f"✓ Saved best model with {self.early_stopping_metric}: {metric_value:.4f}")

        # Also save latest checkpoint
        latest_path = os.path.join(self.checkpoint_dir, "latest_model.pt")
        torch.save(checkpoint, latest_path)

    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        # Load scheduler state if both scheduler exists and has state_dict method
        if self.scheduler and checkpoint.get('scheduler_state_dict'):
            if hasattr(self.scheduler, 'load_state_dict'):
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        if self.mixed_precision and checkpoint.get('scaler_state_dict'):
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        self.current_epoch = checkpoint.get('epoch', 0) + 1
        self.global_step = checkpoint.get('global_step', 0)
        self.best_metrics = checkpoint.get('best_metrics', {})
        self.early_stopping_counter = checkpoint.get('early_stopping_counter', 0)

        self.logger.info(f"Resumed training from epoch {self.current_epoch}")

    def _log_training_step(self, batch_idx: int, total_batches: int, loss_dict: Dict):
        """Log training step."""
        if batch_idx % self.log_interval == 0:
            lr = get_learning_rate(self.optimizer)
            self.logger.info(
                f"Epoch {self.current_epoch}, Step {batch_idx}/{total_batches}: "
                f"Loss: {loss_dict['total_loss']:.4f}, LR: {lr:.2e}"
            )

    def _log_epoch(
        self,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Optional[Dict[str, float]],
        epoch_time: float,
        val_predictions: Optional[Dict[str, torch.Tensor]] = None,
        val_targets: Optional[Dict[str, torch.Tensor]] = None
    ):
        """Log epoch results with nice formatting."""
        # Import format_metrics_table
        from ..evaluation.metrics import format_metrics_table, format_classwise_table

        # Header
        self.logger.info("\n" + "=" * 80)
        self.logger.info(f"  EPOCH {epoch:3d} Summary (Time: {epoch_time:.2f}s)")
        self.logger.info("=" * 80)

        # Training metrics
        self.logger.info("\n  Training Metrics:")
        self.logger.info("  " + "-" * 76)
        self.logger.info(f"    {'Total Loss':<30} {train_metrics.get('total_loss', 0):>10.4f}")
        self.logger.info(f"    {'Learning Rate':<30} {train_metrics.get('lr', 0):>10.2e}")

        # Show key loss components if available
        if 'ce_loss' in train_metrics:
            self.logger.info(f"    {'CE Loss':<30} {train_metrics.get('ce_loss', 0):>10.4f}")
        if 'concept_loss' in train_metrics:
            self.logger.info(f"    {'Concept Loss':<30} {train_metrics.get('concept_loss', 0):>10.4f}")
        if 'kl_loss' in train_metrics:
            self.logger.info(f"    {'KL Loss':<30} {train_metrics.get('kl_loss', 0):>10.4f}")

        # Validation metrics with nice table
        if val_metrics:
            self.logger.info("\n  Validation Metrics:")
            self.logger.info("  " + "-" * 76)

            # Key metrics first
            key_metrics = [
                ('class_accuracy', 'Accuracy'),
                ('class_f1_macro', 'F1 Score (Macro)'),
                ('class_precision_macro', 'Precision (Macro)'),
                ('class_recall_macro', 'Recall (Macro)'),
                ('loss_total_loss', 'Total Loss')
            ]

            for metric_key, metric_name in key_metrics:
                if metric_key in val_metrics:
                    self.logger.info(f"    {metric_name:<30} {val_metrics[metric_key]:>10.4f}")

            # CBM-specific metrics
            if 'concept_completeness_mean' in val_metrics:
                self.logger.info("\n  CBM-Specific Metrics:")
                self.logger.info("  " + "-" * 76)
                self.logger.info(f"    {'Concept Completeness':<30} {val_metrics['concept_completeness_mean']:>10.4f}")
                self.logger.info(f"    {'Concept Sparsity':<30} {val_metrics.get('concept_sparsity', 0):>10.4f}")
                self.logger.info(f"    {'Prediction Confidence':<30} {val_metrics.get('prediction_confidence_mean', 0):>10.4f}")

            # Best model indicator
            if self.early_stopping_counter == 0:
                self.logger.info(f"\n  {'*** NEW BEST MODEL ***':^78}")

            # Optional: detailed per-class metrics
            if self.log_classwise and val_predictions is not None and val_targets is not None:
                try:
                    y_true = val_targets["class_labels"].cpu().numpy()
                    y_pred = torch.argmax(val_predictions["class_probs"], dim=1).cpu().numpy()
                    classwise_str = format_classwise_table(
                        y_true, y_pred,
                        class_names=self.class_names,
                        title="Per-class (Validation)"
                    )
                    self.logger.info("\n" + classwise_str)
                except Exception as e:
                    self.logger.warning(f"Failed to compute classwise report: {e}")

        self.logger.info("=" * 80 + "\n")

    def get_model(self) -> nn.Module:
        """Get the model."""
        return self.model

    def get_training_history(self) -> Dict[str, List]:
        """Get training history."""
        return {**self.train_history, **self.val_history}

    def set_class_names(self, names: List[str]) -> None:
        """Optionally set human-readable class names for reports."""
        self.class_names = list(names)


def create_trainer_from_config(
    model: nn.Module,
    loss_function: CBMLossFunction,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    config: Dict[str, Any]
) -> CBMTrainer:
    """Create trainer from configuration."""
    train_config = config.get("training", {})

    return CBMTrainer(
        model=model,
        loss_function=loss_function,
        optimizer=optimizer,
        scheduler=scheduler,
        device=config.get("device", "cuda" if torch.cuda.is_available() else "cpu"),
        mixed_precision=train_config.get("mixed_precision", True),
        gradient_clip_norm=train_config.get("gradient_clip_norm", None),
        accumulation_steps=train_config.get("accumulation_steps", 1),
        checkpoint_dir=config.get("checkpoint_dir", "./checkpoints"),
        log_interval=train_config.get("log_interval", 10),
        eval_interval=train_config.get("eval_interval", 1),
        save_best_only=train_config.get("save_best_only", True),
        checkpoint_interval=train_config.get("checkpoint_interval", 5),
        early_stopping_patience=train_config.get("early_stopping_patience", 20),
        early_stopping_metric=train_config.get("early_stopping_metric", "class_accuracy"),
        use_tqdm=train_config.get("use_tqdm", True),
        log_classwise=train_config.get("log_classwise", False)
    )
