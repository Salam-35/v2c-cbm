"""Tests for CBM model functionality."""

import pytest
import torch
from v2c_cbm.models.heads import CBMHead, ClassifierHead
from v2c_cbm.models.cbm import V2C_CBM
from v2c_cbm.models.encoder import CustomEncoder


class TestCBMModel:
    """Test CBM model components."""

    def test_cbm_head(self):
        """Test CBM head creation and forward pass."""
        head = CBMHead(in_dim=512, num_concepts=10, mode="sigmoid")

        # Test forward pass
        x = torch.randn(8, 512)
        output = head(x, return_aux=True)

        assert "concept_logits" in output
        assert "concept_probs" in output
        assert output["concept_logits"].shape == (8, 10)
        assert output["concept_probs"].shape == (8, 10)

    def test_classifier_head(self):
        """Test classifier head."""
        head = ClassifierHead(num_concepts=10, num_classes=5, kind="linear")

        # Test forward pass
        x = torch.randn(8, 10)
        output = head(x)

        assert "class_logits" in output
        assert "class_probs" in output
        assert output["class_logits"].shape == (8, 5)
        assert output["class_probs"].shape == (8, 5)

    def test_v2c_cbm_model(self):
        """Test complete V2C-CBM model."""
        # Create components
        encoder = CustomEncoder(backbone="resnet18", pretrained=False, feature_dim=512)
        cbm_head = CBMHead(in_dim=512, num_concepts=10)
        classifier_head = ClassifierHead(num_concepts=10, num_classes=5)

        # Create model
        model = V2C_CBM(
            encoder=encoder,
            cbm_head=cbm_head,
            classifier_head=classifier_head
        )

        # Test forward pass
        x = torch.randn(2, 3, 224, 224)
        output = model(x, return_aux=True)

        assert "image_features" in output
        assert "concept_logits" in output
        assert "concept_probs" in output
        assert "class_logits" in output
        assert "class_probs" in output

        assert output["concept_probs"].shape == (2, 10)
        assert output["class_probs"].shape == (2, 5)