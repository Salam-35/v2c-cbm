"""Optimizer utilities for V2C-CBM training."""

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import (
    StepLR, MultiStepLR, ExponentialLR, CosineAnnealingLR,
    ReduceLROnPlateau, OneCycleLR, CosineAnnealingWarmRestarts
)
from typing import Dict, Any, List, Optional, Union
import math


class WarmupScheduler:
    """Learning rate scheduler with warmup."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        base_scheduler: torch.optim.lr_scheduler._LRScheduler,
        warmup_epochs: int,
        warmup_factor: float = 0.1
    ):
        """
        Args:
            optimizer: PyTorch optimizer
            base_scheduler: Base scheduler to use after warmup
            warmup_epochs: Number of warmup epochs
            warmup_factor: Starting factor for warmup (relative to base LR)
        """
        self.optimizer = optimizer
        self.base_scheduler = base_scheduler
        self.warmup_epochs = warmup_epochs
        self.warmup_factor = warmup_factor
        self.base_lrs = [group['lr'] for group in optimizer.param_groups]
        self.current_epoch = 0

    def step(self):
        """Step the scheduler."""
        if self.current_epoch < self.warmup_epochs:
            # Warmup phase
            alpha = (self.current_epoch + 1) / self.warmup_epochs
            warmup_lr_factor = self.warmup_factor + (1 - self.warmup_factor) * alpha

            for param_group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
                param_group['lr'] = base_lr * warmup_lr_factor
        else:
            # Regular scheduling
            self.base_scheduler.step()

        self.current_epoch += 1

    def get_last_lr(self):
        """Get last learning rate."""
        if self.current_epoch <= self.warmup_epochs:
            alpha = self.current_epoch / self.warmup_epochs
            warmup_lr_factor = self.warmup_factor + (1 - self.warmup_factor) * alpha
            return [base_lr * warmup_lr_factor for base_lr in self.base_lrs]
        else:
            return self.base_scheduler.get_last_lr()


class LayerWiseDecayOptimizer:
    """Optimizer with layer-wise learning rate decay."""

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer_class: type = optim.AdamW,
        base_lr: float = 5e-4,
        decay_rate: float = 0.9,
        weight_decay: float = 0.01,
        **optimizer_kwargs
    ):
        """
        Args:
            model: Model to optimize
            optimizer_class: Optimizer class
            base_lr: Base learning rate
            decay_rate: Decay rate for each layer
            weight_decay: Weight decay
            **optimizer_kwargs: Additional optimizer arguments
        """
        self.model = model
        self.base_lr = base_lr
        self.decay_rate = decay_rate

        # Create parameter groups with layer-wise decay
        param_groups = self._create_layer_groups(weight_decay)

        # Create optimizer
        self.optimizer = optimizer_class(param_groups, **optimizer_kwargs)

    def _create_layer_groups(self, weight_decay: float) -> List[Dict]:
        """Create parameter groups with layer-wise learning rates."""
        param_groups = []

        # Encoder layers (if present)
        if hasattr(self.model, 'encoder'):
            encoder_groups = self._get_encoder_groups(weight_decay)
            param_groups.extend(encoder_groups)

        # CBM head
        if hasattr(self.model, 'cbm_head'):
            cbm_lr = self.base_lr * (self.decay_rate ** 0)  # No decay for head
            param_groups.append({
                'params': list(self.model.cbm_head.parameters()),
                'lr': cbm_lr,
                'weight_decay': weight_decay
            })

        # Classifier head
        if hasattr(self.model, 'classifier_head'):
            clf_lr = self.base_lr * (self.decay_rate ** 0)  # No decay for head
            param_groups.append({
                'params': list(self.model.classifier_head.parameters()),
                'lr': clf_lr,
                'weight_decay': weight_decay
            })

        # Projector (if present)
        if hasattr(self.model, 'projector'):
            proj_lr = self.base_lr * (self.decay_rate ** 0)
            param_groups.append({
                'params': list(self.model.projector.parameters()),
                'lr': proj_lr,
                'weight_decay': weight_decay
            })

        return param_groups

    def _get_encoder_groups(self, weight_decay: float) -> List[Dict]:
        """Get parameter groups for encoder with layer-wise decay."""
        groups = []
        encoder = self.model.encoder

        # Different handling for different encoder types
        if hasattr(encoder, 'vision_encoder'):
            # CLIP-style encoder
            vision_encoder = encoder.vision_encoder
            if hasattr(vision_encoder, 'transformer'):
                transformer = vision_encoder.transformer
                if hasattr(transformer, 'resblocks'):
                    # CLIP transformer blocks
                    num_layers = len(transformer.resblocks)
                    for i, layer in enumerate(transformer.resblocks):
                        layer_lr = self.base_lr * (self.decay_rate ** (num_layers - i))
                        groups.append({
                            'params': list(layer.parameters()),
                            'lr': layer_lr,
                            'weight_decay': weight_decay
                        })

                # Other encoder parts (embedding, etc.)
                other_params = []
                for name, param in vision_encoder.named_parameters():
                    if not any(f'resblocks.{i}' in name for i in range(num_layers)):
                        other_params.append(param)

                if other_params:
                    embed_lr = self.base_lr * (self.decay_rate ** num_layers)
                    groups.append({
                        'params': other_params,
                        'lr': embed_lr,
                        'weight_decay': weight_decay
                    })

        else:
            # Fallback: treat entire encoder as one group
            encoder_lr = self.base_lr * (self.decay_rate ** 1)
            groups.append({
                'params': list(encoder.parameters()),
                'lr': encoder_lr,
                'weight_decay': weight_decay
            })

        return groups

    def get_optimizer(self) -> torch.optim.Optimizer:
        """Get the optimizer."""
        return self.optimizer


def create_optimizer(
    model: torch.nn.Module,
    optimizer_type: str = "adamw",
    lr: float = 5e-4,
    weight_decay: float = 0.01,
    betas: tuple = (0.9, 0.999),
    eps: float = 1e-8,
    momentum: float = 0.9,
    use_layer_decay: bool = False,
    layer_decay_rate: float = 0.9,
    **kwargs
) -> torch.optim.Optimizer:
    """
    Create optimizer for model.

    Args:
        model: Model to optimize
        optimizer_type: Type of optimizer ('adam', 'adamw', 'sgd', 'rmsprop')
        lr: Learning rate
        weight_decay: Weight decay
        betas: Adam beta parameters
        eps: Adam epsilon
        momentum: SGD momentum
        use_layer_decay: Whether to use layer-wise learning rate decay
        layer_decay_rate: Decay rate for layer-wise scheduling
        **kwargs: Additional optimizer arguments

    Returns:
        PyTorch optimizer
    """
    if use_layer_decay:
        optimizer_class = {
            'adam': optim.Adam,
            'adamw': optim.AdamW,
            'sgd': optim.SGD,
            'rmsprop': optim.RMSprop
        }.get(optimizer_type.lower(), optim.AdamW)

        layer_optimizer = LayerWiseDecayOptimizer(
            model=model,
            optimizer_class=optimizer_class,
            base_lr=lr,
            decay_rate=layer_decay_rate,
            weight_decay=weight_decay,
            **kwargs
        )
        return layer_optimizer.get_optimizer()

    # Standard optimizers
    if optimizer_type.lower() == 'adam':
        return optim.Adam(
            model.parameters(),
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            **kwargs
        )

    elif optimizer_type.lower() == 'adamw':
        return optim.AdamW(
            model.parameters(),
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            **kwargs
        )

    elif optimizer_type.lower() == 'sgd':
        return optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            **kwargs
        )

    elif optimizer_type.lower() == 'rmsprop':
        return optim.RMSprop(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            eps=eps,
            **kwargs
        )

    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_type}")


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str = "cosine",
    epochs: int = 100,
    warmup_epochs: int = 0,
    warmup_factor: float = 0.1,
    step_size: int = 30,
    gamma: float = 0.1,
    milestones: Optional[List[int]] = None,
    T_max: Optional[int] = None,
    eta_min: float = 0.0,
    patience: int = 10,
    factor: float = 0.5,
    max_lr: Optional[float] = None,
    T_0: int = 10,
    T_mult: int = 2,
    **kwargs
) -> Union[torch.optim.lr_scheduler._LRScheduler, WarmupScheduler]:
    """
    Create learning rate scheduler.

    Args:
        optimizer: PyTorch optimizer
        scheduler_type: Type of scheduler
        epochs: Total training epochs
        warmup_epochs: Number of warmup epochs
        warmup_factor: Warmup factor
        step_size: Step size for StepLR
        gamma: Gamma for step-based schedulers
        milestones: Milestones for MultiStepLR
        T_max: Maximum iterations for CosineAnnealingLR
        eta_min: Minimum learning rate for cosine scheduling
        patience: Patience for ReduceLROnPlateau
        factor: Factor for ReduceLROnPlateau
        max_lr: Maximum learning rate for OneCycleLR
        T_0: Initial restart period for CosineAnnealingWarmRestarts
        T_mult: Restart period multiplier
        **kwargs: Additional scheduler arguments

    Returns:
        Learning rate scheduler
    """
    # Create base scheduler
    if scheduler_type.lower() == 'step':
        base_scheduler = StepLR(
            optimizer,
            step_size=step_size,
            gamma=gamma,
            **kwargs
        )

    elif scheduler_type.lower() == 'multistep':
        if milestones is None:
            milestones = [epochs // 3, 2 * epochs // 3]
        base_scheduler = MultiStepLR(
            optimizer,
            milestones=milestones,
            gamma=gamma,
            **kwargs
        )

    elif scheduler_type.lower() == 'exponential':
        base_scheduler = ExponentialLR(
            optimizer,
            gamma=gamma,
            **kwargs
        )

    elif scheduler_type.lower() == 'cosine':
        T_max = T_max or epochs - warmup_epochs
        base_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=T_max,
            eta_min=eta_min,
            **kwargs
        )

    elif scheduler_type.lower() == 'plateau':
        return ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=factor,
            patience=patience,
            **kwargs
        )

    elif scheduler_type.lower() == 'onecycle':
        if max_lr is None:
            max_lr = optimizer.param_groups[0]['lr']
        return OneCycleLR(
            optimizer,
            max_lr=max_lr,
            total_steps=epochs,
            **kwargs
        )

    elif scheduler_type.lower() == 'cosine_restart':
        base_scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=T_0,
            T_mult=T_mult,
            eta_min=eta_min,
            **kwargs
        )

    elif scheduler_type.lower() == 'none':
        return None

    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")

    # Add warmup if requested
    if warmup_epochs > 0:
        return WarmupScheduler(
            optimizer=optimizer,
            base_scheduler=base_scheduler,
            warmup_epochs=warmup_epochs,
            warmup_factor=warmup_factor
        )
    else:
        return base_scheduler


def create_optimizer_and_scheduler(
    model: torch.nn.Module,
    config: Dict[str, Any]
) -> tuple:
    """
    Create optimizer and scheduler from configuration.

    Args:
        model: Model to optimize
        config: Configuration dictionary

    Returns:
        Tuple of (optimizer, scheduler)
    """
    # Extract optimizer config
    opt_config = config.get("optimizer", {})
    optimizer = create_optimizer(
        model=model,
        optimizer_type=opt_config.get("type", "adamw"),
        lr=opt_config.get("lr", 5e-4),
        weight_decay=opt_config.get("weight_decay", 0.01),
        betas=opt_config.get("betas", (0.9, 0.999)),
        eps=opt_config.get("eps", 1e-8),
        momentum=opt_config.get("momentum", 0.9),
        use_layer_decay=opt_config.get("use_layer_decay", False),
        layer_decay_rate=opt_config.get("layer_decay_rate", 0.9)
    )

    # Extract scheduler config
    sched_config = config.get("scheduler", {})
    scheduler = create_scheduler(
        optimizer=optimizer,
        scheduler_type=sched_config.get("type", "cosine"),
        epochs=config.get("epochs", 100),
        warmup_epochs=sched_config.get("warmup_epochs", 0),
        warmup_factor=sched_config.get("warmup_factor", 0.1),
        step_size=sched_config.get("step_size", 30),
        gamma=sched_config.get("gamma", 0.1),
        milestones=sched_config.get("milestones", None),
        T_max=sched_config.get("T_max", None),
        eta_min=sched_config.get("eta_min", 0.0),
        patience=sched_config.get("patience", 10),
        factor=sched_config.get("factor", 0.5),
        max_lr=sched_config.get("max_lr", None),
        T_0=sched_config.get("T_0", 10),
        T_mult=sched_config.get("T_mult", 2)
    )

    return optimizer, scheduler


def get_learning_rate(optimizer: torch.optim.Optimizer) -> float:
    """Get current learning rate from optimizer."""
    return optimizer.param_groups[0]['lr']


def adjust_learning_rate(
    optimizer: torch.optim.Optimizer,
    lr: float
):
    """Manually adjust learning rate."""
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr