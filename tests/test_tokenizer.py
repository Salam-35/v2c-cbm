"""Tests for tokenizer functionality."""

import pytest
import torch
import numpy as np
from v2c_cbm.tokenizer.v2c import V2CTokenizer
from v2c_cbm.tokenizer.vocab import VocabularyBuilder


class TestTokenizer:
    """Test tokenizer functionality."""

    def test_vocabulary_builder(self):
        """Test vocabulary builder."""
        builder = VocabularyBuilder()

        # Add some test concepts
        builder.add_class_concepts("class1", ["concept1", "concept2"])
        builder.add_class_concepts("class2", ["concept2", "concept3"])

        concepts, class_to_concepts = builder.finalize_vocabulary()

        assert len(concepts) > 0
        assert "concept1" in concepts
        assert "concept2" in concepts
        assert "concept3" in concepts

    def test_tokenizer_creation(self):
        """Test tokenizer creation."""
        tokenizer = V2CTokenizer()
        assert tokenizer is not None