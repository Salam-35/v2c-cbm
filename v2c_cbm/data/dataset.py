"""Dataset classes for V2C-CBM."""

import json
import os
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset


class WasteDataset(Dataset):
    """
    Dataset for labeled waste classification with concept annotations.

    Supports multiple datasets: Oxford Flowers, Derm7pt, WBCatt, PH2.
    Handles concept labels with support for don't-know (2) values.
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform=None,
        concept_transform=None,
        splits_file: Optional[str] = None,
        concept_labels_file: Optional[str] = None,
        dataset_name: str = "flowers",
        fold: Optional[int] = None,
        use_uncertainty: bool = False,
        uncertainty_threshold_low: float = 0.35,
        uncertainty_threshold_high: float = 0.65,
        treat_dontknow_as: int = 0
    ):
        """
        Args:
            root: Root directory of dataset
            split: 'train', 'val', or 'test'
            transform: Image transforms
            concept_transform: Concept label transforms
            splits_file: JSON file with train/val/test splits
            concept_labels_file: File with concept annotations
            dataset_name: Name of dataset (flowers, derm7pt, wbcatt, ph2)
            fold: Cross-validation fold number (for derm7pt, ph2)
            use_uncertainty: Enable uncertainty handling
            uncertainty_threshold_low: Lower threshold for uncertainty
            uncertainty_threshold_high: Upper threshold for uncertainty
            treat_dontknow_as: How to treat don't-know labels during eval (0 or 1)
        """
        self.root = root
        self.split = split
        self.transform = transform
        self.concept_transform = concept_transform
        self.dataset_name = dataset_name
        self.fold = fold
        self.use_uncertainty = use_uncertainty
        self.uncertainty_threshold_low = uncertainty_threshold_low
        self.uncertainty_threshold_high = uncertainty_threshold_high
        self.treat_dontknow_as = treat_dontknow_as

        # Load splits
        if splits_file and os.path.exists(splits_file):
            self._load_splits_from_json(splits_file)
        else:
            self._auto_discover_splits()

        # Load concept labels if available
        self.concept_labels = None
        if concept_labels_file and os.path.exists(concept_labels_file):
            self._load_concept_labels(concept_labels_file)

        self._load_class_labels()

    def _load_splits_from_json(self, splits_file: str):
        """Load train/val/test splits from JSON file."""
        with open(splits_file, 'r') as f:
            splits_data = json.load(f)

        if self.fold is not None:
            # Cross-validation splits
            fold_key = f"fold_{self.fold}"
            if fold_key in splits_data:
                self.image_paths = splits_data[fold_key][self.split]
            else:
                raise ValueError(f"Fold {self.fold} not found in splits file")
        else:
            # Standard splits
            self.image_paths = splits_data[self.split]

    def _auto_discover_splits(self):
        """Auto-discover images in split directory."""
        split_dir = self._resolve_split_dir(self.split)
        if split_dir is None:
            raise ValueError(
                f"Split directory not found for '{self.split}'. "
                f"Looked under root={self.root} for common variants like Train/Val/Test."
            )

        self.image_paths = []
        for class_dir in sorted(os.listdir(split_dir)):
            class_path = os.path.join(split_dir, class_dir)
            if os.path.isdir(class_path):
                for img_file in sorted(os.listdir(class_path)):
                    if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                        # Preserve actual split folder name discovered on disk
                        rel_path = os.path.join(os.path.basename(split_dir), class_dir, img_file)
                        self.image_paths.append(rel_path)

    def _resolve_split_dir(self, split: str) -> Optional[str]:
        """Resolve split directory in a case-insensitive and alias-friendly way.

        Supports common variants like Train/train, Val/val/validation, Test/test.
        Returns the actual existing directory path or None if not found.
        """
        # 1) Exact match
        exact = os.path.join(self.root, split)
        if os.path.isdir(exact):
            return exact

        # 2) Case-insensitive search among immediate subdirectories
        candidates = {d.lower(): d for d in os.listdir(self.root) if os.path.isdir(os.path.join(self.root, d))}

        # Map aliases
        normalized = split.lower()
        alias_map = {
            'train': ['train', 'tr', 'training'],
            'val': ['val', 'valid', 'validation'],
            'test': ['test', 'te', 'testing']
        }

        # Try direct lower-case match first
        if normalized in candidates:
            return os.path.join(self.root, candidates[normalized])

        # Try aliases
        for key, aliases in alias_map.items():
            if normalized == key or normalized in aliases:
                for a in [*aliases, key]:
                    if a in candidates:
                        return os.path.join(self.root, candidates[a])

        # 3) Try capitalized versions (Train/Val/Test)
        cap = split.capitalize()
        cap_path = os.path.join(self.root, cap)
        if os.path.isdir(cap_path):
            return cap_path

        # Not found
        return None

    def _load_concept_labels(self, concept_labels_file: str):
        """Load concept labels from file."""
        if concept_labels_file.endswith('.json'):
            with open(concept_labels_file, 'r') as f:
                self.concept_labels = json.load(f)
        elif concept_labels_file.endswith('.csv'):
            df = pd.read_csv(concept_labels_file)
            self.concept_labels = {}
            for _, row in df.iterrows():
                img_path = row['image_path']
                concepts = row.drop('image_path').values.astype(float)
                self.concept_labels[img_path] = concepts
        else:
            raise ValueError(f"Unsupported concept labels format: {concept_labels_file}")

    def _load_class_labels(self):
        """Load class labels from directory structure or metadata."""
        if self.dataset_name in ['flowers', 'wbcatt', 'garbage']:
            # Extract class from directory structure
            self.class_labels = {}
            class_to_idx = {}

            for img_path in self.image_paths:
                class_name = os.path.dirname(img_path).split('/')[-1]
                if class_name not in class_to_idx:
                    class_to_idx[class_name] = len(class_to_idx)
                self.class_labels[img_path] = class_to_idx[class_name]

        elif self.dataset_name in ['derm7pt', 'ph2']:
            # Load from metadata CSV
            metadata_file = os.path.join(self.root, 'metadata.csv')
            if os.path.exists(metadata_file):
                df = pd.read_csv(metadata_file)
                self.class_labels = {}
                for _, row in df.iterrows():
                    self.class_labels[row['image_path']] = int(row['class_label'])
            else:
                raise ValueError(f"Metadata file not found for {self.dataset_name}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Returns:
            Dict with keys: 'image', 'class_label', 'concept_labels', 'image_path'
        """
        img_path = self.image_paths[idx]
        full_img_path = os.path.join(self.root, img_path)

        # Load image
        image = Image.open(full_img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        # Get class label
        class_label = self.class_labels[img_path]

        # Get concept labels if available
        concept_labels = None
        concept_mask = None
        if self.concept_labels and img_path in self.concept_labels:
            concept_labels = np.array(self.concept_labels[img_path], dtype=np.float32)

            # Handle uncertainty and don't-know values
            if self.use_uncertainty:
                concept_labels = self._apply_uncertainty_mapping(concept_labels)

            # Create mask for valid concept labels (not don't-know)
            concept_mask = (concept_labels != 2).astype(np.float32)

            # Apply concept transform if provided
            if self.concept_transform:
                concept_labels = self.concept_transform(concept_labels)

            concept_labels = torch.tensor(concept_labels, dtype=torch.float32)
            concept_mask = torch.tensor(concept_mask, dtype=torch.float32)

        return {
            'image': image,
            'class_label': torch.tensor(class_label, dtype=torch.long),
            'concept_labels': concept_labels,
            'concept_mask': concept_mask,
            'image_path': img_path
        }

    def _apply_uncertainty_mapping(self, concept_labels: np.ndarray) -> np.ndarray:
        """Apply uncertainty thresholds to concept labels."""
        # Map continuous values to 0/1/2 based on thresholds
        result = np.copy(concept_labels)

        # Values below low threshold -> 0
        result[concept_labels < self.uncertainty_threshold_low] = 0

        # Values above high threshold -> 1
        result[concept_labels > self.uncertainty_threshold_high] = 1

        # Values in between -> 2 (don't know)
        mask = (concept_labels >= self.uncertainty_threshold_low) & \
               (concept_labels <= self.uncertainty_threshold_high)
        result[mask] = 2

        return result


class UnlabeledDataset(Dataset):
    """Dataset for unlabeled images (inference only)."""

    def __init__(self, root: str, transform=None):
        """
        Args:
            root: Root directory containing unlabeled images
            transform: Image transforms
        """
        self.root = root
        self.transform = transform

        # Discover all images
        self.image_paths = []
        for file_name in sorted(os.listdir(root)):
            if file_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                self.image_paths.append(file_name)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Returns:
            Dict with keys: 'image', 'image_path'
        """
        img_path = self.image_paths[idx]
        full_img_path = os.path.join(self.root, img_path)

        # Load image
        image = Image.open(full_img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        return {
            'image': image,
            'image_path': img_path
        }


def create_concept_aware_dataset(
    root: str,
    split: str,
    dataset_name: str,
    config: Dict,
    transform=None
) -> WasteDataset:
    """Factory function to create dataset with proper concept handling."""

    # Determine concept labels file based on dataset
    concept_files = {
        'derm7pt': 'concept_labels_derm7pt.csv',
        'wbcatt': 'concept_labels_wbcatt.csv',
        'ph2': 'concept_labels_ph2.csv',
        'flowers': None,  # No GT concepts, use V2C only
        'garbage': None   # Will use soft labels from artifacts if available
    }

    # Check if concept_labels_file is explicitly specified in config
    concept_labels_file = config.get('concept_labels_file', None)

    # Otherwise use default based on dataset name
    if concept_labels_file is None and dataset_name in concept_files and concept_files[dataset_name]:
        concept_labels_file = os.path.join(root, concept_files[dataset_name])

    # Determine splits file
    splits_file = None
    if 'splits_file' in config:
        splits_file = config['splits_file']

    return WasteDataset(
        root=root,
        split=split,
        transform=transform,
        concept_labels_file=concept_labels_file,
        splits_file=splits_file,
        dataset_name=dataset_name,
        fold=config.get('fold'),
        use_uncertainty=config.get('use_uncertainty', False),
        uncertainty_threshold_low=config.get('uncertainty_threshold_low', 0.35),
        uncertainty_threshold_high=config.get('uncertainty_threshold_high', 0.65),
        treat_dontknow_as=config.get('treat_dontknow_as', 0)
    )
