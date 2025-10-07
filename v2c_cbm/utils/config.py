"""Configuration utilities for V2C-CBM."""

import os
import yaml
from typing import Dict, Any, Optional
from omegaconf import DictConfig, OmegaConf


def load_config(config_path: str) -> DictConfig:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return OmegaConf.create(config)


def merge_configs(base_config: DictConfig, override_config: DictConfig) -> DictConfig:
    """Merge two configurations."""
    return OmegaConf.merge(base_config, override_config)


def save_config(config: DictConfig, save_path: str):
    """Save configuration to file."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        OmegaConf.save(config, f)


def update_config_with_args(config: DictConfig, args: Dict[str, Any]) -> DictConfig:
    """Update config with command line arguments."""
    for key, value in args.items():
        if value is not None:
            OmegaConf.set(config, key, value)
    return config