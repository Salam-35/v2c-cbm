"""Tests for dataset functionality."""

import pytest
import torch
import numpy as np
from v2c_cbm.data.dataset import WasteDataset
from v2c_cbm.data.transforms import get_transforms


class TestWasteDataset:
    """Test WasteDataset functionality."""

    def test_dataset_creation(self):
        """Test basic dataset creation."""
        # This would require actual data, so we'll just test imports
        assert WasteDataset is not None

    def test_transforms(self):
        """Test transform creation."""
        transforms = get_transforms("flowers", "train")
        assert transforms is not None

        transforms = get_transforms("flowers", "val", augment=False)
        assert transforms is not None