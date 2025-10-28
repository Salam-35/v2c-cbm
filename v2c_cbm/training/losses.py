"""Loss functions for V2C-CBM training."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import numpy as np


class CBMLossFunction(nn.Module):
    """
    Comprehensive loss function for V2C-CBM training.

    Combines multiple loss components:
    1. Class CE loss
    2. Concept supervision (BCE/CE)
    3. KL divergence to priors
    4. Bimodal regularization
    5. Entropy on gamma (bias terms)
    6. IUAV-IP penalty (optional)
    """

    def __init__(
        self,
        lambda_ce: float = 1.0,
        lambda_concept: float = 1.0,
        lambda_kl: float = 0.1,
        lambda_bimodal: float = 0.05,
        lambda_ent_gamma: float = 0.01,
        lambda_iua: float = 0.0,
        concept_supervision: str = "bce",
        kl_mode: str = "batch_conceptwise",
        groups: Optional[List[List[int]]] = None,
        eps: float = 1e-8,
        # Classification loss controls
        ce_type: str = "ce",
        class_weights: Optional[torch.Tensor] = None,
        focal_alpha: float = 1.0,
        focal_gamma: float = 2.0,
        # Concept BCE controls
        concept_pos_weight: Optional[torch.Tensor] = None
    ):
        """
        Args:
            lambda_ce: Weight for class CE loss
            lambda_concept: Weight for concept supervision loss
            lambda_kl: Weight for KL divergence to priors
            lambda_bimodal: Weight for bimodal regularization
            lambda_ent_gamma: Weight for gamma entropy regularization
            lambda_iua: Weight for IUAV-IP penalty
            concept_supervision: 'bce' or 'group_ce'
            kl_mode: 'batch_conceptwise', 'per_sample_classwise', 'classwise_over_batch'
            groups: Mutually exclusive concept groups
            eps: Epsilon for numerical stability
        """
        super().__init__()
        self.lambda_ce = lambda_ce
        self.lambda_concept = lambda_concept
        self.lambda_kl = lambda_kl
        self.lambda_bimodal = lambda_bimodal
        self.lambda_ent_gamma = lambda_ent_gamma
        self.lambda_iua = lambda_iua
        self.concept_supervision = concept_supervision
        self.kl_mode = kl_mode
        self.groups = groups or []
        self.eps = eps
        self.ce_type = ce_type
        self.class_weights = class_weights
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.concept_pos_weight = concept_pos_weight

        # Create group masks
        self._create_group_masks()

    def _create_group_masks(self):
        """Create masks for grouped concepts."""
        if not self.groups:
            self.group_masks = None
            return

        max_concept_idx = max(max(group) for group in self.groups)
        self.group_masks = []

        for group in self.groups:
            mask = torch.zeros(max_concept_idx + 1, dtype=torch.bool)
            mask[torch.tensor(group)] = True
            self.group_masks.append(mask)

    def forward(
        self,
        model_output: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        priors: Optional[torch.Tensor] = None,
        return_components: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined loss.

        Args:
            model_output: Output from V2C-CBM model
            targets: Target dictionary with 'class_labels', 'concept_labels', 'concept_mask'
            priors: Concept priors [batch_size, num_concepts] or [num_concepts, num_classes]
            return_components: Whether to return individual loss components

        Returns:
            Dictionary with total loss and optionally individual components
        """
        device = model_output["class_logits"].device
        batch_size = model_output["class_logits"].size(0)

        loss_dict = {}
        total_loss = torch.tensor(0.0, device=device)

        # 1. Class CE loss
        if self.lambda_ce > 0:
            class_loss = self._compute_class_loss(
                model_output["class_logits"],
                targets["class_labels"]
            )
            total_loss += self.lambda_ce * class_loss
            if return_components:
                loss_dict["class_loss"] = class_loss

        # 2. Concept supervision loss
        if self.lambda_concept > 0 and targets.get("concept_labels") is not None:
            concept_loss = self._compute_concept_loss(
                model_output["concept_logits"],
                model_output["concept_probs"],
                targets["concept_labels"],
                targets.get("concept_mask")
            )
            total_loss += self.lambda_concept * concept_loss
            if return_components:
                loss_dict["concept_loss"] = concept_loss

        # 3. KL divergence to priors
        if self.lambda_kl > 0 and priors is not None:
            kl_loss = self._compute_kl_loss(
                model_output["concept_probs"],
                targets["class_labels"],
                priors
            )
            total_loss += self.lambda_kl * kl_loss
            if return_components:
                loss_dict["kl_loss"] = kl_loss

        # 4. Bimodal regularization
        if self.lambda_bimodal > 0:
            bimodal_loss = self._compute_bimodal_loss(
                model_output["concept_probs"]
            )
            total_loss += self.lambda_bimodal * bimodal_loss
            if return_components:
                loss_dict["bimodal_loss"] = bimodal_loss

        # 5. Entropy on gamma
        if self.lambda_ent_gamma > 0:
            gamma_loss = self._compute_gamma_entropy_loss(model_output)
            total_loss += self.lambda_ent_gamma * gamma_loss
            if return_components:
                loss_dict["gamma_loss"] = gamma_loss

        # 6. IUAV-IP penalty
        if self.lambda_iua > 0 and targets.get("concept_labels") is not None:
            iua_loss = self._compute_iuav_penalty(
                model_output["concept_probs"],
                targets["concept_labels"],
                targets.get("concept_mask")
            )
            total_loss += self.lambda_iua * iua_loss
            if return_components:
                loss_dict["iua_loss"] = iua_loss

        loss_dict["total_loss"] = total_loss
        return loss_dict

    def _compute_class_loss(
        self,
        class_logits: torch.Tensor,
        class_labels: torch.Tensor
    ) -> torch.Tensor:
        """Compute class classification loss (CE or Focal/weighted)."""
        if self.ce_type == "focal":
            criterion = FocalLoss(alpha=self.focal_alpha, gamma=self.focal_gamma)
            return criterion(class_logits, class_labels)
        else:
            weight = None
            if self.class_weights is not None:
                # Ensure device and dtype
                weight = self.class_weights.to(class_logits.device, dtype=class_logits.dtype)
            return F.cross_entropy(class_logits, class_labels, weight=weight)

    def _compute_concept_loss(
        self,
        concept_logits: torch.Tensor,
        concept_probs: torch.Tensor,
        concept_labels: torch.Tensor,
        concept_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute concept supervision loss."""
        if self.concept_supervision == "bce":
            return self._compute_concept_bce_loss(
                concept_logits, concept_labels, concept_mask
            )
        elif self.concept_supervision == "group_ce":
            return self._compute_concept_group_ce_loss(
                concept_logits, concept_labels, concept_mask
            )
        else:
            raise ValueError(f"Unknown concept supervision: {self.concept_supervision}")

    def _compute_concept_bce_loss(
        self,
        concept_logits: torch.Tensor,
        concept_labels: torch.Tensor,
        concept_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute BCE loss for independent concepts."""
        pos_weight = None
        if self.concept_pos_weight is not None:
            pos_weight = self.concept_pos_weight.to(concept_logits.device, dtype=concept_logits.dtype)

        loss = F.binary_cross_entropy_with_logits(
            concept_logits,
            concept_labels,
            pos_weight=pos_weight,
            reduction='none'
        )

        # Apply mask to ignore don't-know labels
        if concept_mask is not None:
            loss = loss * concept_mask

        return loss.mean()

    def _compute_concept_group_ce_loss(
        self,
        concept_logits: torch.Tensor,
        concept_labels: torch.Tensor,
        concept_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute CE loss for grouped concepts."""
        if not self.groups:
            # Fallback to BCE if no groups defined
            return self._compute_concept_bce_loss(concept_logits, concept_labels, concept_mask)

        device = concept_logits.device
        total_loss = torch.tensor(0.0, device=device)
        num_groups = 0

        # Process each group
        for group in self.groups:
            group_indices = torch.tensor(group, device=device)
            if len(group_indices) <= 1:
                continue

            group_logits = concept_logits[:, group_indices]
            group_labels = concept_labels[:, group_indices]

            # Convert to class indices (assuming one-hot or similar)
            group_targets = torch.argmax(group_labels, dim=1)

            # Apply mask if available
            if concept_mask is not None:
                group_mask = concept_mask[:, group_indices].any(dim=1)
                if group_mask.any():
                    group_loss = F.cross_entropy(
                        group_logits[group_mask],
                        group_targets[group_mask]
                    )
                    total_loss += group_loss
                    num_groups += 1
            else:
                group_loss = F.cross_entropy(group_logits, group_targets)
                total_loss += group_loss
                num_groups += 1

        # Handle ungrouped concepts with BCE
        ungrouped_indices = []
        grouped_indices = set()
        for group in self.groups:
            grouped_indices.update(group)

        for i in range(concept_logits.size(1)):
            if i not in grouped_indices:
                ungrouped_indices.append(i)

        if ungrouped_indices:
            ungrouped_indices = torch.tensor(ungrouped_indices, device=device)
            ungrouped_logits = concept_logits[:, ungrouped_indices]
            ungrouped_labels = concept_labels[:, ungrouped_indices]
            ungrouped_mask = concept_mask[:, ungrouped_indices] if concept_mask is not None else None

            ungrouped_loss = self._compute_concept_bce_loss(
                ungrouped_logits, ungrouped_labels, ungrouped_mask
            )
            total_loss += ungrouped_loss
            num_groups += 1

        return total_loss / max(num_groups, 1)

    def _compute_kl_loss(
        self,
        concept_probs: torch.Tensor,
        class_labels: torch.Tensor,
        priors: torch.Tensor
    ) -> torch.Tensor:
        """Compute KL divergence to priors."""
        if self.kl_mode == "batch_conceptwise":
            return self._compute_batch_conceptwise_kl(concept_probs, class_labels, priors)
        elif self.kl_mode == "per_sample_classwise":
            return self._compute_per_sample_classwise_kl(concept_probs, class_labels, priors)
        elif self.kl_mode == "classwise_over_batch":
            return self._compute_classwise_over_batch_kl(concept_probs, class_labels, priors)
        else:
            raise ValueError(f"Unknown KL mode: {self.kl_mode}")

    def _compute_batch_conceptwise_kl(
        self,
        concept_probs: torch.Tensor,
        class_labels: torch.Tensor,
        priors: torch.Tensor
    ) -> torch.Tensor:
        """Compute batch concept-wise KL divergence."""
        # concept_probs: [batch_size, num_concepts]
        # priors: [num_concepts, num_classes] or [batch_size, num_concepts]

        # Ensure priors is on the same device as concept_probs
        if priors.device != concept_probs.device:
            priors = priors.to(concept_probs.device)

        if priors.dim() == 2 and priors.size(0) == concept_probs.size(1):
            # priors is [num_concepts, num_classes], need to index by class
            batch_priors = priors[:, class_labels].T  # [batch_size, num_concepts]
        else:
            # priors is already [batch_size, num_concepts]
            batch_priors = priors

        # Compute mean predicted concepts over batch
        mean_concept_probs = concept_probs.mean(dim=0, keepdim=True)
        mean_concept_probs = mean_concept_probs.expand_as(batch_priors)

        # Clamp for numerical stability
        mean_concept_probs = torch.clamp(mean_concept_probs, self.eps, 1 - self.eps)
        batch_priors = torch.clamp(batch_priors, self.eps, 1 - self.eps)

        # Compute KL divergence
        kl_div = F.kl_div(
            torch.log(mean_concept_probs),
            batch_priors,
            reduction='none'
        )

        return kl_div.mean()

    def _compute_per_sample_classwise_kl(
        self,
        concept_probs: torch.Tensor,
        class_labels: torch.Tensor,
        priors: torch.Tensor
    ) -> torch.Tensor:
        """Compute per-sample class-wise KL divergence."""
        if priors.dim() == 2 and priors.size(0) == concept_probs.size(1):
            # priors is [num_concepts, num_classes]
            batch_priors = priors[:, class_labels].T  # [batch_size, num_concepts]
        else:
            batch_priors = priors

        # Clamp for stability
        concept_probs = torch.clamp(concept_probs, self.eps, 1 - self.eps)
        batch_priors = torch.clamp(batch_priors, self.eps, 1 - self.eps)

        # Compute KL for each sample
        kl_div = F.kl_div(
            torch.log(concept_probs),
            batch_priors,
            reduction='none'
        )

        return kl_div.sum(dim=1).mean()

    def _compute_classwise_over_batch_kl(
        self,
        concept_probs: torch.Tensor,
        class_labels: torch.Tensor,
        priors: torch.Tensor
    ) -> torch.Tensor:
        """Compute class-wise KL over batch."""
        # Ensure priors is on the same device as concept_probs
        if priors.device != concept_probs.device:
            priors = priors.to(concept_probs.device)

        unique_classes = torch.unique(class_labels)
        total_kl = torch.tensor(0.0, device=concept_probs.device)

        for class_idx in unique_classes:
            class_mask = class_labels == class_idx
            if class_mask.sum() == 0:
                continue

            # Get concepts for this class
            class_concepts = concept_probs[class_mask]
            mean_class_concepts = class_concepts.mean(dim=0)

            # Get prior for this class
            if priors.dim() == 2 and priors.size(0) == concept_probs.size(1):
                class_prior = priors[:, class_idx]
            else:
                class_prior = priors[class_mask].mean(dim=0)

            # Clamp and compute KL
            mean_class_concepts = torch.clamp(mean_class_concepts, self.eps, 1 - self.eps)
            class_prior = torch.clamp(class_prior, self.eps, 1 - self.eps)

            kl = F.kl_div(
                torch.log(mean_class_concepts),
                class_prior,
                reduction='sum'
            )
            total_kl += kl

        return total_kl / len(unique_classes)

    def _compute_bimodal_loss(self, concept_probs: torch.Tensor) -> torch.Tensor:
        """Compute bimodal regularization loss."""
        # Encourage concepts to be near 0 or 1
        bimodal_penalty = concept_probs * (1 - concept_probs)
        return bimodal_penalty.mean()

    def _compute_gamma_entropy_loss(self, model_output: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute gamma entropy loss."""
        if "aux" in model_output and "gamma_entropy" in model_output["aux"]:
            return model_output["aux"]["gamma_entropy"]
        else:
            # Fallback: no gamma entropy available
            return torch.tensor(0.0, device=model_output["class_logits"].device)

    def _compute_iuav_penalty(
        self,
        concept_probs: torch.Tensor,
        concept_labels: torch.Tensor,
        concept_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute IUAV-IP penalty for confident wrong concepts."""
        # Identify mismatched concepts
        predicted_concepts = (concept_probs > 0.5).float()
        mismatches = (predicted_concepts != concept_labels).float()

        # Penalty for confident wrong predictions
        confidence = torch.max(concept_probs, 1 - concept_probs)
        penalty = confidence * mismatches

        # Apply mask if available
        if concept_mask is not None:
            penalty = penalty * concept_mask

        return penalty.mean()


class FocalLoss(nn.Module):
    """Focal loss for handling class imbalance."""

    def __init__(self, alpha: float = 1.0, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


class WeightedBCELoss(nn.Module):
    """Weighted BCE loss for concept supervision."""

    def __init__(self, pos_weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        loss = F.binary_cross_entropy_with_logits(
            inputs,
            targets,
            pos_weight=self.pos_weight,
            reduction='none'
        )

        if mask is not None:
            loss = loss * mask

        return loss.mean()


def create_loss_function(config: Dict) -> CBMLossFunction:
    """Create loss function from configuration."""
    loss_config = config.get("loss", {})

    # Optional class weights (list/array) and concept pos_weight
    class_weights = None
    if loss_config.get("class_weights") is not None:
        class_weights = torch.tensor(loss_config.get("class_weights"), dtype=torch.float32)

    concept_pos_weight = None
    if loss_config.get("concept_pos_weight") is not None:
        concept_pos_weight = torch.tensor(loss_config.get("concept_pos_weight"), dtype=torch.float32)

    return CBMLossFunction(
        lambda_ce=loss_config.get("lambda_ce", 1.0),
        lambda_concept=loss_config.get("lambda_concept", 1.0),
        lambda_kl=loss_config.get("lambda_kl", 0.1),
        lambda_bimodal=loss_config.get("lambda_bimodal", 0.05),
        lambda_ent_gamma=loss_config.get("lambda_ent_gamma", 0.01),
        lambda_iua=loss_config.get("lambda_iua", 0.0),
        concept_supervision=loss_config.get("concept_supervision", "bce"),
        kl_mode=loss_config.get("kl_mode", "batch_conceptwise"),
        groups=config.get("groups", []),
        eps=loss_config.get("eps", 1e-8),
        ce_type=loss_config.get("ce_type", "ce"),
        class_weights=class_weights,
        focal_alpha=loss_config.get("focal_alpha", 1.0),
        focal_gamma=loss_config.get("focal_gamma", 2.0),
        concept_pos_weight=concept_pos_weight
    )
