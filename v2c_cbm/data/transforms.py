"""Image transforms for V2C-CBM."""

from typing import Dict, Any
import torch
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode


def get_transforms(
    dataset_name: str = "flowers",
    split: str = "train",
    image_size: int = 224,
    mean: tuple = (0.485, 0.456, 0.406),
    std: tuple = (0.229, 0.224, 0.225),
    augment: bool = True
) -> transforms.Compose:
    """
    Get image transforms for different datasets and splits.

    Args:
        dataset_name: Name of dataset (flowers, derm7pt, wbcatt, ph2)
        split: train/val/test
        image_size: Target image size
        mean: Normalization mean
        std: Normalization std
        augment: Whether to apply data augmentation

    Returns:
        Composed transforms
    """

    if split == "train" and augment:
        # Training transforms with augmentation
        transform_list = [
            transforms.Resize((image_size + 32, image_size + 32), interpolation=InterpolationMode.BICUBIC),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
        ]

        # Dataset-specific augmentations
        if dataset_name in ["derm7pt", "ph2"]:
            # Medical images - more conservative augmentation
            transform_list.extend([
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
                transforms.RandomRotation(10),
            ])
        elif dataset_name == "flowers":
            # Natural images - standard augmentation
            transform_list.extend([
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.RandomRotation(15),
            ])
        elif dataset_name == "wbcatt":
            # Microscopy images - minimal augmentation
            transform_list.extend([
                transforms.ColorJitter(brightness=0.05, contrast=0.05),
                transforms.RandomRotation(5),
            ])

        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])

    else:
        # Validation/test transforms (no augmentation)
        transform_list = [
            transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ]

    return transforms.Compose(transform_list)


def get_clip_transforms(
    split: str = "train",
    image_size: int = 224,
    augment: bool = True
) -> transforms.Compose:
    """
    Get CLIP-compatible transforms.

    Args:
        split: train/val/test
        image_size: Target image size
        augment: Whether to apply data augmentation

    Returns:
        CLIP-compatible transforms
    """
    # CLIP uses different normalization
    clip_mean = (0.48145466, 0.4578275, 0.40821073)
    clip_std = (0.26862954, 0.26130258, 0.27577711)

    if split == "train" and augment:
        return transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=clip_mean, std=clip_std)
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=clip_mean, std=clip_std)
        ])


def get_biomedclip_transforms(
    split: str = "train",
    image_size: int = 224,
    augment: bool = True
) -> transforms.Compose:
    """
    Get BioMedCLIP-compatible transforms.

    Args:
        split: train/val/test
        image_size: Target image size
        augment: Whether to apply data augmentation

    Returns:
        BioMedCLIP-compatible transforms
    """
    # BioMedCLIP typically uses ImageNet normalization
    imagenet_mean = (0.485, 0.456, 0.406)
    imagenet_std = (0.229, 0.224, 0.225)

    if split == "train" and augment:
        return transforms.Compose([
            transforms.Resize((image_size + 32, image_size + 32), interpolation=InterpolationMode.BICUBIC),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std)
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std)
        ])


def create_transforms_from_config(config: Dict[str, Any]) -> Dict[str, transforms.Compose]:
    """
    Create transforms for all splits from config.

    Args:
        config: Configuration dictionary

    Returns:
        Dictionary with transforms for each split
    """
    dataset_name = config.get("dataset_name", "flowers")
    image_size = config.get("image_size", 224)
    encoder_type = config.get("encoder_type", "clip")

    # Choose transform function based on encoder
    if encoder_type == "biomedclip":
        transform_fn = get_biomedclip_transforms
    elif encoder_type == "clip":
        transform_fn = get_clip_transforms
    else:
        transform_fn = get_transforms

    transforms_dict = {}
    for split in ["train", "val", "test"]:
        augment = (split == "train") and config.get("augment", True)

        if encoder_type in ["clip", "biomedclip"]:
            transforms_dict[split] = transform_fn(
                split=split,
                image_size=image_size,
                augment=augment
            )
        else:
            transforms_dict[split] = transform_fn(
                dataset_name=dataset_name,
                split=split,
                image_size=image_size,
                augment=augment
            )

    return transforms_dict


class ConceptLabelTransform:
    """Transform for concept labels."""

    def __init__(self, num_concepts: int, groups: list = None):
        """
        Args:
            num_concepts: Total number of concepts
            groups: List of concept groups for mutual exclusivity
        """
        self.num_concepts = num_concepts
        self.groups = groups or []

    def __call__(self, concept_labels: torch.Tensor) -> torch.Tensor:
        """
        Apply transforms to concept labels.

        Args:
            concept_labels: Concept labels tensor

        Returns:
            Transformed concept labels
        """
        # Ensure proper shape
        if concept_labels.dim() == 0:
            concept_labels = concept_labels.unsqueeze(0)

        # Pad or truncate to expected number of concepts
        if len(concept_labels) < self.num_concepts:
            # Pad with -1 (unknown/don't care)
            padding = torch.full((self.num_concepts - len(concept_labels),), -1.0)
            concept_labels = torch.cat([concept_labels, padding])
        elif len(concept_labels) > self.num_concepts:
            # Truncate
            concept_labels = concept_labels[:self.num_concepts]

        return concept_labels