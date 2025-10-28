"""Main V2C-CBM model implementation."""

import torch
import torch.nn as nn
from typing import Dict, Optional, List, Union
import numpy as np
import math

from .encoder import create_encoder, get_encoder_feature_dim
from .heads import CBMHead, ClassifierHead, ProjectorHead, create_cbm_head, create_classifier_head


class V2C_CBM(nn.Module):
    """
    Vision-to-Concept Concept Bottleneck Model.

    This model combines:
    1. Image encoder (CLIP/BioMedCLIP/Custom)
    2. Concept projector (maps image features to concept space)
    3. CBM head (predicts concept probabilities)
    4. Classifier head (predicts classes from concepts)
    """

    def __init__(
        self,
        encoder: nn.Module,
        cbm_head: CBMHead,
        classifier_head: ClassifierHead,
        concept_text_emb: Optional[torch.Tensor] = None,
        projector: Union[str, ProjectorHead] = "dot",
        temperature: float = 0.07,
        projector_bias_p0: float = 0.05
    ):
        """
        Args:
            encoder: Image encoder module
            cbm_head: CBM head for concept prediction
            classifier_head: Classifier head for class prediction
            concept_text_emb: Pre-computed concept text embeddings [num_concepts, text_dim]
            projector: Projector type or module for concept alignment
            temperature: Temperature for similarity scaling
        """
        super().__init__()
        self.encoder = encoder
        self.cbm_head = cbm_head
        self.classifier_head = classifier_head
        self.temperature = temperature

        # Get dimensions
        self.feature_dim = get_encoder_feature_dim(encoder)
        self.num_concepts = cbm_head.num_concepts
        self.num_classes = classifier_head.num_classes

        # Set up concept text embeddings
        if concept_text_emb is not None:
            self.register_buffer("concept_text_emb", concept_text_emb)
        else:
            self.concept_text_emb = None

        # Set up projector
        if isinstance(projector, str):
            if concept_text_emb is not None:
                text_dim = concept_text_emb.shape[1]
                self.projector = ProjectorHead(
                    image_dim=self.feature_dim,
                    text_dim=text_dim,
                    proj_type=projector
                )
            else:
                # Simple linear projection to concept space
                self.projector = nn.Linear(self.feature_dim, self.num_concepts)
        else:
            self.projector = projector

        # Learnable per-concept bias (logit space) for projector path
        # Initialize to a sparse prior p0 (default 5%) to avoid all-ones activations
        p0 = float(projector_bias_p0)
        p0 = min(max(p0, 1e-4), 1.0 - 1e-4)
        init_logit = math.log(p0 / (1.0 - p0))
        self.projector_bias = nn.Parameter(torch.full((self.num_concepts,), init_logit))

    def forward(
        self,
        images: torch.Tensor,
        concept_mask: Optional[torch.Tensor] = None,
        return_aux: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through V2C-CBM.

        Args:
            images: Input images [batch_size, 3, H, W]
            concept_mask: Mask for valid concepts [batch_size, num_concepts]
            return_aux: Whether to return auxiliary information

        Returns:
            Dictionary containing predictions and auxiliary information
        """
        batch_size = images.size(0)

        # Extract image features
        image_features = self.encoder(images)

        # Get concept predictions
        if self.concept_text_emb is not None and hasattr(self.projector, 'forward'):
            # Use projector with text embeddings to get concept similarities
            concept_scores = self.projector(image_features, self.concept_text_emb)
            # Scale by temperature
            concept_scores = concept_scores / self.temperature

            # NOTE: Do not add CBM head linear bias to projector-based scores.
            # Adding the linear bias here can heavily shift logits and cause
            # saturation when combined with low temperatures, leading to
            # persistent 0/1 concept probabilities and vanishing gradients.

            # Add learnable per-concept logit shift (acts as threshold)
            concept_scores = concept_scores + self.projector_bias

            # Apply activation
            if self.cbm_head.mode == "sigmoid":
                concept_probs = torch.sigmoid(concept_scores)
            elif self.cbm_head.mode == "softmax":
                concept_probs = torch.softmax(concept_scores, dim=-1)
            else:
                raise ValueError(f"Unknown CBM mode: {self.cbm_head.mode}")

            # Apply bias_gamma if enabled (can be disabled via config)
            if self.cbm_head.use_bias_gamma and hasattr(self.cbm_head, 'gamma'):
                concept_probs = concept_probs * torch.sigmoid(self.cbm_head.gamma)

            cbm_output = {
                "concept_probs": concept_probs,
                "concept_logits": concept_scores
            }
        else:
            # Direct prediction from image features (learned prototypes)
            cbm_output = self.cbm_head(image_features, return_aux=return_aux)

        concept_logits = cbm_output["concept_logits"]
        concept_probs = cbm_output["concept_probs"]

        # Get class predictions
        classifier_output = self.classifier_head(concept_probs, concept_mask)
        class_logits = classifier_output["class_logits"]
        class_probs = classifier_output["class_probs"]

        # Prepare output
        output = {
            "image_features": image_features,
            "concept_logits": concept_logits,
            "concept_probs": concept_probs,
            "class_logits": class_logits,
            "class_probs": class_probs
        }

        # Add auxiliary information
        if return_aux:
            aux_info = {}

            # CBM auxiliary info
            if "aux" in cbm_output:
                aux_info.update(cbm_output["aux"])

            # Concept scores if using projector
            if self.concept_text_emb is not None and hasattr(self.projector, 'forward'):
                concept_scores = self.projector(image_features, self.concept_text_emb)
                aux_info["concept_scores"] = concept_scores

            # Temperature
            aux_info["temperature"] = torch.tensor(self.temperature)

            output["aux"] = aux_info

        return output

    def predict_concepts(
        self,
        images: torch.Tensor,
        threshold: float = 0.5,
        return_probs: bool = False
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Predict binary concept activations.

        Args:
            images: Input images
            threshold: Threshold for binarization
            return_probs: Whether to return probabilities

        Returns:
            Binary concept predictions or dict with probs and predictions
        """
        output = self.forward(images, return_aux=False)
        concept_probs = output["concept_probs"]
        concept_preds = (concept_probs > threshold).float()

        if return_probs:
            return {
                "predictions": concept_preds,
                "probabilities": concept_probs
            }
        else:
            return concept_preds

    def predict_classes(
        self,
        images: torch.Tensor,
        concept_mask: Optional[torch.Tensor] = None,
        return_probs: bool = False
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Predict class labels.

        Args:
            images: Input images
            concept_mask: Concept mask
            return_probs: Whether to return probabilities

        Returns:
            Class predictions or dict with probs and predictions
        """
        output = self.forward(images, concept_mask=concept_mask, return_aux=False)
        class_probs = output["class_probs"]
        class_preds = torch.argmax(class_probs, dim=1)

        if return_probs:
            return {
                "predictions": class_preds,
                "probabilities": class_probs
            }
        else:
            return class_preds

    def intervene_concepts(
        self,
        images: torch.Tensor,
        concept_interventions: Dict[int, float],
        concept_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Perform concept interventions.

        Args:
            images: Input images
            concept_interventions: Dict mapping concept indices to intervention values
            concept_mask: Concept mask

        Returns:
            Predictions with interventions applied
        """
        # Get initial concept predictions
        output = self.forward(images, concept_mask=concept_mask, return_aux=False)
        concept_probs = output["concept_probs"].clone()

        # Apply interventions
        for concept_idx, value in concept_interventions.items():
            if 0 <= concept_idx < self.num_concepts:
                concept_probs[:, concept_idx] = value

        # Get class predictions with intervened concepts
        classifier_output = self.classifier_head(concept_probs, concept_mask)

        return {
            "original_concept_probs": output["concept_probs"],
            "intervened_concept_probs": concept_probs,
            "intervened_class_logits": classifier_output["class_logits"],
            "intervened_class_probs": classifier_output["class_probs"]
        }

    def get_concept_importance(
        self,
        images: torch.Tensor,
        class_idx: int,
        method: str = "gradient"
    ) -> torch.Tensor:
        """
        Compute concept importance for a specific class.

        Args:
            images: Input images
            class_idx: Target class index
            method: Importance computation method

        Returns:
            Concept importance scores [batch_size, num_concepts]
        """
        if method == "gradient":
            return self._gradient_importance(images, class_idx)
        elif method == "integrated_gradients":
            return self._integrated_gradients_importance(images, class_idx)
        elif method == "intervention":
            return self._intervention_importance(images, class_idx)
        else:
            raise ValueError(f"Unknown importance method: {method}")

    def _gradient_importance(self, images: torch.Tensor, class_idx: int) -> torch.Tensor:
        """Compute gradient-based importance."""
        images.requires_grad_(True)

        output = self.forward(images, return_aux=False)
        class_logits = output["class_logits"]
        target_logits = class_logits[:, class_idx]

        # Compute gradients w.r.t. concept probabilities
        gradients = torch.autograd.grad(
            outputs=target_logits.sum(),
            inputs=output["concept_probs"],
            create_graph=False,
            retain_graph=False
        )[0]

        # Importance = gradient * concept_prob
        importance = gradients * output["concept_probs"]

        return importance.abs()

    def _integrated_gradients_importance(
        self,
        images: torch.Tensor,
        class_idx: int,
        steps: int = 50
    ) -> torch.Tensor:
        """Compute integrated gradients importance."""
        batch_size = images.size(0)
        importance = torch.zeros(batch_size, self.num_concepts, device=images.device)

        # Get baseline (zero concepts)
        baseline_concepts = torch.zeros(batch_size, self.num_concepts, device=images.device)

        # Get actual concept predictions
        output = self.forward(images, return_aux=False)
        actual_concepts = output["concept_probs"]

        # Integrate gradients along path
        for i in range(steps + 1):
            alpha = i / steps
            interpolated_concepts = baseline_concepts + alpha * (actual_concepts - baseline_concepts)
            interpolated_concepts.requires_grad_(True)

            # Forward through classifier only
            classifier_output = self.classifier_head(interpolated_concepts)
            target_logits = classifier_output["class_logits"][:, class_idx]

            # Compute gradients
            gradients = torch.autograd.grad(
                outputs=target_logits.sum(),
                inputs=interpolated_concepts,
                create_graph=False,
                retain_graph=False
            )[0]

            importance += gradients

        # Average and multiply by difference
        importance = importance / steps * (actual_concepts - baseline_concepts)

        return importance.abs()

    def _intervention_importance(self, images: torch.Tensor, class_idx: int) -> torch.Tensor:
        """Compute intervention-based importance."""
        batch_size = images.size(0)

        # Get baseline predictions
        baseline_output = self.forward(images, return_aux=False)
        baseline_probs = baseline_output["class_probs"][:, class_idx]

        importance = torch.zeros(batch_size, self.num_concepts, device=images.device)

        # Test intervention for each concept
        for concept_idx in range(self.num_concepts):
            # Intervene on this concept (set to 0)
            intervened_output = self.intervene_concepts(
                images,
                {concept_idx: 0.0}
            )
            intervened_probs = intervened_output["intervened_class_probs"][:, class_idx]

            # Importance = change in prediction
            importance[:, concept_idx] = (baseline_probs - intervened_probs).abs()

        return importance

    def freeze_encoder(self):
        """Freeze the image encoder."""
        for param in self.encoder.parameters():
            param.requires_grad = False

    def unfreeze_encoder(self):
        """Unfreeze the image encoder."""
        for param in self.encoder.parameters():
            param.requires_grad = True

    def get_model_info(self) -> Dict:
        """Get model information."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        return {
            "feature_dim": self.feature_dim,
            "num_concepts": self.num_concepts,
            "num_classes": self.num_classes,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "encoder_type": type(self.encoder).__name__,
            "cbm_mode": self.cbm_head.mode,
            "classifier_type": self.classifier_head.kind,
            "has_text_embeddings": self.concept_text_emb is not None,
            "temperature": self.temperature
        }


def create_v2c_cbm_from_config(config: Dict) -> V2C_CBM:
    """
    Create V2C-CBM model from configuration.

    Args:
        config: Configuration dictionary

    Returns:
        V2C_CBM model instance
    """
    # Temporarily disable struct mode for config updates
    from omegaconf import OmegaConf
    is_struct = OmegaConf.is_struct(config)
    if is_struct:
        OmegaConf.set_struct(config, False)

    # Ensure required dimensions are available, allow fallback to dataset section
    if "num_concepts" not in config and isinstance(config.get("dataset"), dict):
        ds = config.get("dataset")
        if isinstance(ds, dict) and "num_concepts" in ds:
            config["num_concepts"] = ds["num_concepts"]
    if "num_classes" not in config and isinstance(config.get("dataset"), dict):
        ds = config.get("dataset")
        if isinstance(ds, dict) and "num_classes" in ds:
            config["num_classes"] = ds["num_classes"]

    # Create encoder
    encoder_config = config.get("encoder", {})
    encoder = create_encoder(
        encoder_type=encoder_config.get("type", "clip"),
        config=encoder_config
    )

    # Update feature dimension in config
    config["feature_dim"] = get_encoder_feature_dim(encoder)

    # Re-enable struct mode if it was enabled
    if is_struct:
        OmegaConf.set_struct(config, True)

    # Create heads
    cbm_head = create_cbm_head(config)
    classifier_head = create_classifier_head(config)

    # Load concept text embeddings if available
    concept_text_emb = None
    if "concept_text_emb_path" in config:
        concept_text_emb = torch.from_numpy(
            np.load(config["concept_text_emb_path"])
        ).float()

    # Create model
    model = V2C_CBM(
        encoder=encoder,
        cbm_head=cbm_head,
        classifier_head=classifier_head,
        concept_text_emb=concept_text_emb,
        projector=config.get("projector", "dot"),
        temperature=config.get("temperature", 0.07),
        projector_bias_p0=config.get("projector_bias_p0", 0.05)
    )

    return model
