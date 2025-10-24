"""DataLoader utilities for V2C-CBM."""

from typing import Dict, Optional, Tuple
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
import numpy as np

from .dataset import WasteDataset, UnlabeledDataset, create_concept_aware_dataset
from .transforms import create_transforms_from_config


def create_dataloader(
    dataset: torch.utils.data.Dataset,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = False,
    sampler: Optional[torch.utils.data.Sampler] = None
) -> DataLoader:
    """
    Create a DataLoader with proper settings.

    Args:
        dataset: Dataset to load
        batch_size: Batch size
        shuffle: Whether to shuffle data (ignored if sampler is provided)
        num_workers: Number of worker processes
        pin_memory: Whether to pin memory
        drop_last: Whether to drop last incomplete batch
        sampler: Custom sampler

    Returns:
        DataLoader instance
    """
    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        collate_fn=collate_fn
    )


def collate_fn(batch):
    """
    Custom collate function to handle variable concept labels.

    Args:
        batch: List of samples from dataset

    Returns:
        Batched data
    """
    # Separate different components
    images = torch.stack([item['image'] for item in batch])
    # Standardize to plural key for batches
    class_labels = torch.stack([item['class_label'] for item in batch])
    image_paths = [item['image_path'] for item in batch]

    # Handle concept labels and masks
    concept_labels = None
    concept_masks = None

    if batch[0]['concept_labels'] is not None:
        concept_labels = torch.stack([item['concept_labels'] for item in batch])
        concept_masks = torch.stack([item['concept_mask'] for item in batch])

    return {
        'image': images,
        'class_labels': class_labels,
        'concept_labels': concept_labels,
        'concept_mask': concept_masks,
        'image_path': image_paths
    }


def create_balanced_sampler(dataset: WasteDataset) -> WeightedRandomSampler:
    """
    Create a balanced sampler for imbalanced datasets.

    Args:
        dataset: Dataset to sample from

    Returns:
        WeightedRandomSampler
    """
    # Count class frequencies
    class_counts = {}
    for idx in range(len(dataset)):
        class_label = dataset.class_labels[dataset.image_paths[idx]]
        class_counts[class_label] = class_counts.get(class_label, 0) + 1

    # Calculate weights
    total_samples = len(dataset)
    num_classes = len(class_counts)
    weights = []

    for idx in range(len(dataset)):
        class_label = dataset.class_labels[dataset.image_paths[idx]]
        weight = total_samples / (num_classes * class_counts[class_label])
        weights.append(weight)

    return WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights),
        replacement=True
    )


def create_dataloaders_from_config(
    config: Dict,
    dataset_root: str,
    splits: Tuple[str, ...] = ("train", "val", "test")
) -> Dict[str, DataLoader]:
    """
    Create dataloaders for all splits from configuration.

    Args:
        config: Configuration dictionary
        dataset_root: Root directory of dataset
        splits: Splits to create loaders for

    Returns:
        Dictionary mapping split names to DataLoaders
    """
    # Get transforms
    transforms_dict = create_transforms_from_config(config)

    # Create datasets and loaders
    dataloaders = {}

    for split in splits:
        # Create dataset
        dataset = create_concept_aware_dataset(
            root=dataset_root,
            split=split,
            dataset_name=config.get("dataset_name", config.get("name", "custom")),
            config=config,
            transform=transforms_dict[split]
        )

        # Determine batch size and other parameters
        if split == "train":
            batch_size = config.get("batch_size", 32)
            shuffle = True
            drop_last = True

            # Create balanced sampler if requested
            sampler = None
            if config.get("use_balanced_sampler", False):
                sampler = create_balanced_sampler(dataset)
                shuffle = False  # Sampler handles shuffling

        else:
            batch_size = config.get("eval_batch_size", config.get("batch_size", 32))
            shuffle = False
            drop_last = False
            sampler = None

        # Create dataloader
        dataloader = create_dataloader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=config.get("num_workers", 4),
            pin_memory=config.get("pin_memory", True),
            drop_last=drop_last,
            sampler=sampler
        )

        dataloaders[split] = dataloader

    return dataloaders


def create_inference_dataloader(
    root: str,
    config: Dict,
    batch_size: Optional[int] = None
) -> DataLoader:
    """
    Create dataloader for inference on unlabeled data.

    Args:
        root: Root directory with unlabeled images
        config: Configuration dictionary
        batch_size: Batch size (uses config if None)

    Returns:
        DataLoader for unlabeled data
    """
    # Get transforms (use test transforms)
    transforms_dict = create_transforms_from_config(config)
    transform = transforms_dict["test"]

    # Create unlabeled dataset
    dataset = UnlabeledDataset(root=root, transform=transform)

    # Create dataloader
    batch_size = batch_size or config.get("eval_batch_size", config.get("batch_size", 32))

    return create_dataloader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.get("num_workers", 4),
        pin_memory=config.get("pin_memory", True),
        drop_last=False
    )


def get_concept_statistics(dataloader: DataLoader) -> Dict[str, np.ndarray]:
    """
    Compute concept label statistics from a dataloader.

    Args:
        dataloader: DataLoader to analyze

    Returns:
        Dictionary with concept statistics
    """
    all_concept_labels = []
    all_concept_masks = []

    for batch in dataloader:
        if batch['concept_labels'] is not None:
            all_concept_labels.append(batch['concept_labels'].cpu().numpy())
            all_concept_masks.append(batch['concept_mask'].cpu().numpy())

    if not all_concept_labels:
        return {}

    # Concatenate all batches
    concept_labels = np.concatenate(all_concept_labels, axis=0)
    concept_masks = np.concatenate(all_concept_masks, axis=0)

    # Compute statistics
    num_concepts = concept_labels.shape[1]
    stats = {}

    for k in range(num_concepts):
        # Get valid labels for this concept (mask == 1)
        valid_mask = concept_masks[:, k] == 1
        if valid_mask.sum() > 0:
            valid_labels = concept_labels[valid_mask, k]
            stats[f"concept_{k}"] = {
                "mean": float(valid_labels.mean()),
                "std": float(valid_labels.std()),
                "min": float(valid_labels.min()),
                "max": float(valid_labels.max()),
                "positive_rate": float((valid_labels > 0.5).mean()),
                "num_valid": int(valid_mask.sum()),
                "num_missing": int((~valid_mask).sum())
            }

    return stats
