"""Concept quantization for V2C tokenizer."""

import numpy as np
from typing import List, Dict, Tuple, Optional
import torch
import torch.nn.functional as F


class ConceptQuantizer:
    """Quantize continuous concept scores to discrete values."""

    def __init__(
        self,
        quantization_method: str = "threshold",
        threshold: float = 0.5,
        num_bins: int = 3,
        adaptive: bool = False
    ):
        """
        Args:
            quantization_method: 'threshold', 'kmeans', 'uniform', 'adaptive'
            threshold: Threshold for binary quantization
            num_bins: Number of bins for multi-level quantization
            adaptive: Whether to use adaptive thresholds
        """
        self.quantization_method = quantization_method
        self.threshold = threshold
        self.num_bins = num_bins
        self.adaptive = adaptive
        self.bin_edges = None
        self.fitted = False

    def fit(self, concept_scores: np.ndarray):
        """
        Fit quantizer to concept scores.

        Args:
            concept_scores: Concept scores array [samples, concepts]
        """
        if self.quantization_method == "uniform":
            # Uniform binning between min and max
            self.bin_edges = []
            for k in range(concept_scores.shape[1]):
                scores_k = concept_scores[:, k]
                edges = np.linspace(scores_k.min(), scores_k.max(), self.num_bins + 1)
                self.bin_edges.append(edges)

        elif self.quantization_method == "adaptive":
            # Adaptive thresholds based on percentiles
            self.bin_edges = []
            for k in range(concept_scores.shape[1]):
                scores_k = concept_scores[:, k]
                percentiles = np.linspace(0, 100, self.num_bins + 1)
                edges = np.percentile(scores_k, percentiles)
                self.bin_edges.append(edges)

        elif self.quantization_method == "kmeans":
            # K-means based quantization
            try:
                from sklearn.cluster import KMeans
                self.bin_edges = []
                for k in range(concept_scores.shape[1]):
                    scores_k = concept_scores[:, k].reshape(-1, 1)
                    kmeans = KMeans(n_clusters=self.num_bins, random_state=42)
                    kmeans.fit(scores_k)
                    centers = sorted(kmeans.cluster_centers_.flatten())
                    # Create edges between centers
                    edges = [scores_k.min()]
                    for i in range(len(centers) - 1):
                        edges.append((centers[i] + centers[i + 1]) / 2)
                    edges.append(scores_k.max())
                    self.bin_edges.append(np.array(edges))
            except ImportError:
                # Fallback to uniform if sklearn not available
                self.quantization_method = "uniform"
                self.fit(concept_scores)
                return

        self.fitted = True

    def quantize(self, concept_scores: np.ndarray) -> np.ndarray:
        """
        Quantize concept scores.

        Args:
            concept_scores: Concept scores array [samples, concepts]

        Returns:
            Quantized scores
        """
        if self.quantization_method == "threshold":
            return (concept_scores > self.threshold).astype(np.float32)

        elif self.quantization_method in ["uniform", "adaptive", "kmeans"]:
            if not self.fitted:
                raise ValueError("Quantizer must be fitted before use")

            quantized = np.zeros_like(concept_scores)
            for k in range(concept_scores.shape[1]):
                scores_k = concept_scores[:, k]
                edges = self.bin_edges[k]
                bins = np.digitize(scores_k, edges) - 1
                bins = np.clip(bins, 0, self.num_bins - 1)
                # Map bins to [0, 1] range
                quantized[:, k] = bins / (self.num_bins - 1)

            return quantized

        else:
            raise ValueError(f"Unknown quantization method: {self.quantization_method}")

    def quantize_batch(self, concept_scores: torch.Tensor) -> torch.Tensor:
        """
        Quantize batch of concept scores (PyTorch version).

        Args:
            concept_scores: Concept scores tensor [batch, concepts]

        Returns:
            Quantized scores tensor
        """
        if self.quantization_method == "threshold":
            return (concept_scores > self.threshold).float()

        elif self.quantization_method in ["uniform", "adaptive", "kmeans"]:
            if not self.fitted:
                raise ValueError("Quantizer must be fitted before use")

            device = concept_scores.device
            quantized = torch.zeros_like(concept_scores)

            for k in range(concept_scores.shape[1]):
                scores_k = concept_scores[:, k]
                edges = torch.tensor(self.bin_edges[k], device=device)

                # Find bin indices
                bins = torch.searchsorted(edges[1:], scores_k, right=False)
                bins = torch.clamp(bins, 0, self.num_bins - 1)

                # Map to [0, 1] range
                quantized[:, k] = bins.float() / (self.num_bins - 1)

            return quantized

        else:
            raise ValueError(f"Unknown quantization method: {self.quantization_method}")


class ConceptActivationQuantizer:
    """Quantize concept activations with uncertainty estimation."""

    def __init__(
        self,
        low_threshold: float = 0.35,
        high_threshold: float = 0.65,
        uncertainty_mode: str = "entropy"
    ):
        """
        Args:
            low_threshold: Lower threshold for certain negative
            high_threshold: Upper threshold for certain positive
            uncertainty_mode: 'entropy', 'margin', or 'variance'
        """
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
        self.uncertainty_mode = uncertainty_mode

    def quantize_with_uncertainty(
        self,
        concept_probs: torch.Tensor,
        return_uncertainty: bool = True
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Quantize concept probabilities with uncertainty estimation.

        Args:
            concept_probs: Concept probabilities [batch, concepts]
            return_uncertainty: Whether to return uncertainty scores

        Returns:
            Tuple of (quantized_concepts, uncertainty_scores)
        """
        batch_size, num_concepts = concept_probs.shape

        # Quantize based on thresholds
        quantized = torch.full_like(concept_probs, 2.0)  # Start with "don't know"
        quantized[concept_probs < self.low_threshold] = 0.0  # Certain negative
        quantized[concept_probs > self.high_threshold] = 1.0  # Certain positive

        uncertainty_scores = None
        if return_uncertainty:
            if self.uncertainty_mode == "entropy":
                # Entropy-based uncertainty
                eps = 1e-8
                entropy = -(concept_probs * torch.log(concept_probs + eps) +
                           (1 - concept_probs) * torch.log(1 - concept_probs + eps))
                uncertainty_scores = entropy / np.log(2)  # Normalize to [0, 1]

            elif self.uncertainty_mode == "margin":
                # Margin from decision boundary (0.5)
                uncertainty_scores = 1.0 - 2.0 * torch.abs(concept_probs - 0.5)

            elif self.uncertainty_mode == "variance":
                # Variance of Bernoulli distribution
                uncertainty_scores = concept_probs * (1 - concept_probs) * 4  # Scale to [0, 1]

        return quantized, uncertainty_scores

    def apply_uncertainty_mask(
        self,
        concept_labels: torch.Tensor,
        uncertainty_scores: torch.Tensor,
        uncertainty_threshold: float = 0.7
    ) -> torch.Tensor:
        """
        Apply uncertainty masking to concept labels.

        Args:
            concept_labels: Concept labels [batch, concepts]
            uncertainty_scores: Uncertainty scores [batch, concepts]
            uncertainty_threshold: Threshold for masking

        Returns:
            Mask tensor (1 = use, 0 = ignore)
        """
        # Don't use labels with high uncertainty
        mask = uncertainty_scores < uncertainty_threshold

        # Also mask "don't know" labels (value 2)
        mask = mask & (concept_labels != 2.0)

        return mask.float()


class GumbelQuantizer:
    """Gumbel-based differentiable quantization."""

    def __init__(self, temperature: float = 1.0, hard: bool = False):
        """
        Args:
            temperature: Gumbel softmax temperature
            hard: Whether to use hard (non-differentiable) quantization
        """
        self.temperature = temperature
        self.hard = hard

    def quantize(self, concept_logits: torch.Tensor) -> torch.Tensor:
        """
        Apply Gumbel quantization to concept logits.

        Args:
            concept_logits: Concept logits [batch, concepts]

        Returns:
            Quantized concept scores
        """
        # Convert logits to probabilities for binary case
        probs = torch.sigmoid(concept_logits)

        # Create binary logits (negative, positive)
        binary_logits = torch.stack([1 - probs, probs], dim=-1)
        binary_logits = torch.log(binary_logits + 1e-8)

        # Apply Gumbel softmax
        quantized = F.gumbel_softmax(
            binary_logits,
            tau=self.temperature,
            hard=self.hard,
            dim=-1
        )

        # Return positive class probabilities
        return quantized[..., 1]


def create_quantizer_from_config(config: Dict) -> ConceptQuantizer:
    """
    Create quantizer from configuration.

    Args:
        config: Configuration dictionary

    Returns:
        ConceptQuantizer instance
    """
    quantizer_config = config.get("quantizer", {})

    return ConceptQuantizer(
        quantization_method=quantizer_config.get("method", "threshold"),
        threshold=quantizer_config.get("threshold", 0.5),
        num_bins=quantizer_config.get("num_bins", 3),
        adaptive=quantizer_config.get("adaptive", False)
    )