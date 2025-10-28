"""CBM and classifier heads for V2C-CBM."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Dict, Tuple
import numpy as np


class CBMHead(nn.Module):
    """Concept Bottleneck Model head with support for grouped concepts."""

    def __init__(
        self,
        in_dim: int,
        num_concepts: int,
        mode: str = "sigmoid",
        groups: Optional[List[List[int]]] = None,
        bias_init: float = 0.0,
        use_bias_gamma: bool = True
    ):
        """
        Args:
            in_dim: Input feature dimension
            num_concepts: Number of concepts
            mode: 'sigmoid' for independent concepts or 'grouped_softmax' for grouped
            groups: List of mutually exclusive concept groups
            bias_init: Initial bias value
            use_bias_gamma: Whether to use explicit bias term gamma for entropy regularization
        """
        super().__init__()
        self.in_dim = in_dim
        self.num_concepts = num_concepts
        self.mode = mode
        self.groups = groups or []
        self.use_bias_gamma = use_bias_gamma

        # Concept prediction layer
        self.concept_layer = nn.Linear(in_dim, num_concepts, bias=True)

        # Initialize bias
        if bias_init != 0.0:
            nn.init.constant_(self.concept_layer.bias, bias_init)

        # Explicit bias gamma for entropy regularization
        if use_bias_gamma:
            self.gamma = nn.Parameter(torch.zeros(num_concepts))

        # Create group masks for efficient computation
        self._create_group_masks()

    def _create_group_masks(self):
        """Create masks for grouped softmax computation."""
        if not self.groups:
            self.group_masks = None
            return

        # Create masks for each group
        self.group_masks = []
        self.ungrouped_mask = torch.ones(self.num_concepts, dtype=torch.bool)

        for group in self.groups:
            group_tensor = torch.tensor(group, dtype=torch.long)
            mask = torch.zeros(self.num_concepts, dtype=torch.bool)
            mask[group_tensor] = True
            self.group_masks.append(mask)

            # Update ungrouped mask
            self.ungrouped_mask[group_tensor] = False

        # Register as buffers
        for i, mask in enumerate(self.group_masks):
            self.register_buffer(f"group_mask_{i}", mask)
        self.register_buffer("ungrouped_mask", self.ungrouped_mask)

    def forward(
        self,
        features: torch.Tensor,
        return_aux: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through CBM head.

        Args:
            features: Input features [batch_size, in_dim]
            return_aux: Whether to return auxiliary information

        Returns:
            Dictionary with concept logits, probabilities, and auxiliary info
        """
        batch_size = features.size(0)

        # Get concept logits
        concept_logits = self.concept_layer(features)

        # Add explicit bias gamma if used
        if self.use_bias_gamma:
            concept_logits = concept_logits + self.gamma.unsqueeze(0)

        # Apply activation based on mode
        if self.mode == "sigmoid":
            concept_probs = torch.sigmoid(concept_logits)

        elif self.mode == "grouped_softmax":
            concept_probs = torch.zeros_like(concept_logits)

            # Apply softmax within each group
            if self.group_masks is not None:
                for i, group in enumerate(self.groups):
                    group_mask = getattr(self, f"group_mask_{i}")
                    group_logits = concept_logits[:, group_mask]
                    group_probs = F.softmax(group_logits, dim=1)
                    concept_probs[:, group_mask] = group_probs

                # Apply sigmoid to ungrouped concepts
                if self.ungrouped_mask.any():
                    ungrouped_logits = concept_logits[:, self.ungrouped_mask]
                    ungrouped_probs = torch.sigmoid(ungrouped_logits)
                    concept_probs[:, self.ungrouped_mask] = ungrouped_probs
            else:
                # Fallback to sigmoid if no groups
                concept_probs = torch.sigmoid(concept_logits)

        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        result = {
            "concept_logits": concept_logits,
            "concept_probs": concept_probs
        }

        # Add auxiliary information if requested
        if return_aux:
            aux_info = {}

            # Gamma bias term
            if self.use_bias_gamma:
                aux_info["gamma"] = self.gamma
                aux_info["gamma_entropy"] = self._compute_gamma_entropy()

            # Group information
            if self.group_masks is not None:
                aux_info["group_masks"] = [
                    getattr(self, f"group_mask_{i}") for i in range(len(self.groups))
                ]
                aux_info["ungrouped_mask"] = self.ungrouped_mask

            # Concept entropy
            aux_info["concept_entropy"] = self._compute_concept_entropy(concept_probs)

            result["aux"] = aux_info

        return result

    def _compute_gamma_entropy(self) -> torch.Tensor:
        """Compute entropy of gamma (bias) terms."""
        if not self.use_bias_gamma:
            return torch.tensor(0.0, device=self.gamma.device)

        # Apply sigmoid to gamma and compute entropy
        gamma_probs = torch.sigmoid(self.gamma)
        eps = 1e-8
        entropy = -(gamma_probs * torch.log(gamma_probs + eps) +
                   (1 - gamma_probs) * torch.log(1 - gamma_probs + eps))

        return entropy.mean()

    def _compute_concept_entropy(self, concept_probs: torch.Tensor) -> torch.Tensor:
        """Compute entropy of concept probabilities."""
        eps = 1e-8
        entropy = -(concept_probs * torch.log(concept_probs + eps) +
                   (1 - concept_probs) * torch.log(1 - concept_probs + eps))

        return entropy

    def get_concept_activations(
        self,
        features: torch.Tensor,
        threshold: float = 0.5
    ) -> torch.Tensor:
        """
        Get binary concept activations.

        Args:
            features: Input features
            threshold: Threshold for binarization

        Returns:
            Binary concept activations
        """
        output = self.forward(features)
        return (output["concept_probs"] > threshold).float()


class ClassifierHead(nn.Module):
    """Classifier head that takes concept predictions as input."""

    def __init__(
        self,
        num_concepts: int,
        num_classes: int,
        kind: str = "linear",
        hidden_dim: Optional[int] = None,
        dropout: float = 0.0,
        use_concept_mask: bool = True,
        input_norm: str = "none"
    ):
        """
        Args:
            num_concepts: Number of input concepts
            num_classes: Number of output classes
            kind: 'linear' or 'mlp'
            hidden_dim: Hidden dimension for MLP (required if kind='mlp')
            dropout: Dropout probability
            use_concept_mask: Whether to use concept masking for missing concepts
        """
        super().__init__()
        self.num_concepts = num_concepts
        self.num_classes = num_classes
        self.kind = kind
        self.use_concept_mask = use_concept_mask
        self.input_norm = input_norm

        # Optional input normalization to stabilize small-magnitude inputs
        if input_norm == "batchnorm":
            self.input_bn = nn.BatchNorm1d(num_concepts)
        else:
            self.input_bn = None

        if kind == "linear":
            self.classifier = nn.Linear(num_concepts, num_classes)

        elif kind == "mlp":
            if hidden_dim is None:
                hidden_dim = max(64, num_concepts // 2)

            layers = [
                nn.Linear(num_concepts, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes)
            ]
            self.classifier = nn.Sequential(*layers)

        else:
            raise ValueError(f"Unknown classifier kind: {kind}")

    def forward(
        self,
        concept_probs: torch.Tensor,
        concept_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through classifier.

        Args:
            concept_probs: Concept probabilities [batch_size, num_concepts]
            concept_mask: Mask for valid concepts [batch_size, num_concepts]

        Returns:
            Dictionary with class logits and probabilities
        """
        # Apply concept mask if provided
        if self.use_concept_mask and concept_mask is not None:
            # Zero out invalid concepts
            masked_concepts = concept_probs * concept_mask
        else:
            masked_concepts = concept_probs

        # Optional normalization
        if self.input_bn is not None:
            # BatchNorm1d expects [N, C]
            masked_concepts = self.input_bn(masked_concepts)

        # Get class logits
        class_logits = self.classifier(masked_concepts)
        class_probs = F.softmax(class_logits, dim=1)

        return {
            "class_logits": class_logits,
            "class_probs": class_probs
        }


class ProjectorHead(nn.Module):
    """Projector for concept-image feature alignment."""

    def __init__(
        self,
        image_dim: int,
        text_dim: int,
        proj_type: str = "dot",
        hidden_dim: Optional[int] = None
    ):
        """
        Args:
            image_dim: Image feature dimension
            text_dim: Text feature dimension
            proj_type: 'dot' for dot product or 'mlp' for MLP projection
            hidden_dim: Hidden dimension for MLP
        """
        super().__init__()
        self.image_dim = image_dim
        self.text_dim = text_dim
        self.proj_type = proj_type

        if proj_type == "dot":
            # Simple dot product - require same dimensions
            if image_dim != text_dim:
                self.image_proj = nn.Linear(image_dim, text_dim)
            else:
                self.image_proj = nn.Identity()

        elif proj_type == "mlp":
            if hidden_dim is None:
                hidden_dim = max(image_dim, text_dim)

            self.image_proj = nn.Sequential(
                nn.Linear(image_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, text_dim)
            )

        else:
            raise ValueError(f"Unknown projector type: {proj_type}")

    def forward(
        self,
        image_features: torch.Tensor,
        concept_text_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute concept scores from image and text features.

        Args:
            image_features: Image features [batch_size, image_dim]
            concept_text_emb: Concept text embeddings [num_concepts, text_dim]

        Returns:
            Concept scores [batch_size, num_concepts]
        """
        # Project image features
        projected_image = self.image_proj(image_features)

        # Normalize features
        projected_image = projected_image / projected_image.norm(dim=-1, keepdim=True)
        concept_text_emb = concept_text_emb / concept_text_emb.norm(dim=-1, keepdim=True)

        # Compute similarity scores
        concept_scores = torch.matmul(projected_image, concept_text_emb.T)

        return concept_scores


class AdaptiveCBMHead(CBMHead):
    """CBM head with adaptive thresholds and uncertainty estimation."""

    def __init__(
        self,
        in_dim: int,
        num_concepts: int,
        mode: str = "sigmoid",
        groups: Optional[List[List[int]]] = None,
        use_adaptive_threshold: bool = True,
        uncertainty_mode: str = "entropy"
    ):
        """
        Args:
            in_dim: Input feature dimension
            num_concepts: Number of concepts
            mode: Activation mode
            groups: Concept groups
            use_adaptive_threshold: Whether to learn adaptive thresholds
            uncertainty_mode: Uncertainty estimation mode
        """
        super().__init__(in_dim, num_concepts, mode, groups)

        self.use_adaptive_threshold = use_adaptive_threshold
        self.uncertainty_mode = uncertainty_mode

        # Learnable thresholds
        if use_adaptive_threshold:
            self.thresholds = nn.Parameter(torch.full((num_concepts,), 0.5))

    def forward(
        self,
        features: torch.Tensor,
        return_aux: bool = False
    ) -> Dict[str, torch.Tensor]:
        """Forward pass with uncertainty estimation."""
        result = super().forward(features, return_aux)

        # Add uncertainty estimation
        if return_aux:
            uncertainty = self._compute_uncertainty(result["concept_probs"])
            result["aux"]["uncertainty"] = uncertainty

            if self.use_adaptive_threshold:
                result["aux"]["thresholds"] = self.thresholds

        return result

    def _compute_uncertainty(self, concept_probs: torch.Tensor) -> torch.Tensor:
        """Compute concept uncertainty."""
        if self.uncertainty_mode == "entropy":
            eps = 1e-8
            entropy = -(concept_probs * torch.log(concept_probs + eps) +
                       (1 - concept_probs) * torch.log(1 - concept_probs + eps))
            return entropy / np.log(2)  # Normalize to [0, 1]

        elif self.uncertainty_mode == "margin":
            return 1.0 - 2.0 * torch.abs(concept_probs - 0.5)

        elif self.uncertainty_mode == "variance":
            return 4.0 * concept_probs * (1 - concept_probs)

        else:
            raise ValueError(f"Unknown uncertainty mode: {self.uncertainty_mode}")

    def get_adaptive_predictions(
        self,
        features: torch.Tensor,
        uncertainty_threshold: float = 0.7
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get predictions with adaptive thresholds and uncertainty masking.

        Args:
            features: Input features
            uncertainty_threshold: Threshold for uncertainty masking

        Returns:
            Tuple of (predictions, uncertainty_mask)
        """
        output = self.forward(features, return_aux=True)
        concept_probs = output["concept_probs"]
        uncertainty = output["aux"]["uncertainty"]

        # Apply adaptive thresholds
        if self.use_adaptive_threshold:
            thresholds = self.thresholds.unsqueeze(0)
            predictions = (concept_probs > thresholds).float()
        else:
            predictions = (concept_probs > 0.5).float()

        # Create uncertainty mask
        uncertainty_mask = uncertainty < uncertainty_threshold

        return predictions, uncertainty_mask


def create_cbm_head(config: Dict) -> CBMHead:
    """Create CBM head from configuration."""
    head_config = config.get("cbm_head", {})

    return CBMHead(
        in_dim=config["feature_dim"],
        num_concepts=config["num_concepts"],
        mode=head_config.get("mode", "sigmoid"),
        groups=config.get("groups", []),
        bias_init=head_config.get("bias_init", 0.0),
        use_bias_gamma=head_config.get("use_bias_gamma", True)
    )


def create_classifier_head(config: Dict) -> ClassifierHead:
    """Create classifier head from configuration."""
    clf_config = config.get("classifier_head", {})

    return ClassifierHead(
        num_concepts=config["num_concepts"],
        num_classes=config["num_classes"],
        kind=clf_config.get("kind", "linear"),
        hidden_dim=clf_config.get("hidden_dim", None),
        dropout=clf_config.get("dropout", 0.0),
        use_concept_mask=clf_config.get("use_concept_mask", True),
        input_norm=clf_config.get("input_norm", "none")
    )
