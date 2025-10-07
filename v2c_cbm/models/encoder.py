"""Image encoders for V2C-CBM."""

import torch
import torch.nn as nn
from typing import Optional, Union, Dict, Any
import warnings


class CLIPEncoder(nn.Module):
    """CLIP image encoder wrapper."""

    def __init__(
        self,
        model_name: str = "ViT-L/14",
        pretrained: bool = True,
        finetune: bool = False,
        freeze_layers: Optional[int] = None
    ):
        """
        Args:
            model_name: CLIP model name
            pretrained: Whether to load pretrained weights
            finetune: Whether to allow finetuning
            freeze_layers: Number of layers to freeze (None = freeze all if not finetuning)
        """
        super().__init__()
        self.model_name = model_name
        self.pretrained = pretrained
        self.finetune = finetune
        self.freeze_layers = freeze_layers

        # Load CLIP model
        self._load_clip_model()

        # Set up finetuning
        self._setup_finetuning()

    def _load_clip_model(self):
        """Load CLIP model."""
        try:
            import open_clip
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                self.model_name,
                pretrained='openai' if self.pretrained else None
            )
            self.vision_encoder = self.model.visual
            self.feature_dim = self.model.visual.output_dim
            self.backend = "open_clip"

        except ImportError:
            try:
                import clip
                self.model, self.preprocess = clip.load(self.model_name)
                self.vision_encoder = self.model.visual

                # Get feature dimension
                if hasattr(self.vision_encoder, 'output_dim'):
                    self.feature_dim = self.vision_encoder.output_dim
                elif hasattr(self.model, 'visual'):
                    # Try to infer from a dummy forward pass
                    dummy_input = torch.randn(1, 3, 224, 224)
                    with torch.no_grad():
                        dummy_output = self.vision_encoder(dummy_input)
                    self.feature_dim = dummy_output.shape[-1]
                else:
                    self.feature_dim = 768  # Default for ViT-B

                self.backend = "clip"

            except ImportError:
                raise ImportError(
                    "Neither open_clip nor clip is available. "
                    "Install with: pip install open-clip-torch or pip install clip-by-openai"
                )

    def _setup_finetuning(self):
        """Setup model for finetuning or freezing."""
        if not self.finetune:
            # Freeze all parameters
            for param in self.vision_encoder.parameters():
                param.requires_grad = False
        else:
            # Enable finetuning
            for param in self.vision_encoder.parameters():
                param.requires_grad = True

            # Optionally freeze early layers
            if self.freeze_layers is not None:
                self._freeze_early_layers(self.freeze_layers)

    def _freeze_early_layers(self, num_layers: int):
        """Freeze the first num_layers transformer layers."""
        if hasattr(self.vision_encoder, 'transformer'):
            transformer = self.vision_encoder.transformer
            if hasattr(transformer, 'resblocks'):
                # CLIP-style transformer
                for i, layer in enumerate(transformer.resblocks):
                    if i < num_layers:
                        for param in layer.parameters():
                            param.requires_grad = False
            elif hasattr(transformer, 'layers'):
                # Alternative structure
                for i, layer in enumerate(transformer.layers):
                    if i < num_layers:
                        for param in layer.parameters():
                            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through image encoder.

        Args:
            x: Input images [batch_size, 3, H, W]

        Returns:
            Image features [batch_size, feature_dim]
        """
        features = self.vision_encoder(x)

        # Ensure features are normalized
        features = features / features.norm(dim=-1, keepdim=True)

        return features

    def get_feature_dim(self) -> int:
        """Get output feature dimension."""
        return self.feature_dim


class BioMedCLIPEncoder(nn.Module):
    """BioMedCLIP image encoder wrapper."""

    def __init__(
        self,
        model_name: str = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        pretrained: bool = True,
        finetune: bool = False,
        freeze_layers: Optional[int] = None
    ):
        """
        Args:
            model_name: BioMedCLIP model name
            pretrained: Whether to load pretrained weights
            finetune: Whether to allow finetuning
            freeze_layers: Number of layers to freeze
        """
        super().__init__()
        self.model_name = model_name
        self.pretrained = pretrained
        self.finetune = finetune
        self.freeze_layers = freeze_layers

        # Load BioMedCLIP model
        self._load_biomedclip_model()

        # Set up finetuning
        self._setup_finetuning()

    def _load_biomedclip_model(self):
        """Load BioMedCLIP model."""
        try:
            from transformers import AutoModel, AutoProcessor

            if self.pretrained:
                self.model = AutoModel.from_pretrained(self.model_name)
                self.processor = AutoProcessor.from_pretrained(self.model_name)
            else:
                # Load architecture only
                self.model = AutoModel.from_pretrained(
                    self.model_name,
                    ignore_mismatched_sizes=True
                )
                self.processor = AutoProcessor.from_pretrained(self.model_name)

            self.vision_encoder = self.model.vision_model
            self.feature_dim = self.model.config.vision_config.hidden_size

        except ImportError:
            raise ImportError(
                "transformers library is required for BioMedCLIP. "
                "Install with: pip install transformers"
            )
        except Exception as e:
            # Fallback to a generic ViT if BioMedCLIP is not available
            warnings.warn(f"Failed to load BioMedCLIP ({e}), using generic ViT")
            self._load_fallback_model()

    def _load_fallback_model(self):
        """Load fallback vision transformer."""
        try:
            from transformers import ViTModel, ViTImageProcessor

            self.model = ViTModel.from_pretrained('google/vit-base-patch16-224')
            self.processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224')
            self.vision_encoder = self.model
            self.feature_dim = 768

        except Exception:
            raise RuntimeError("Failed to load any vision model")

    def _setup_finetuning(self):
        """Setup model for finetuning or freezing."""
        if not self.finetune:
            # Freeze all parameters
            for param in self.vision_encoder.parameters():
                param.requires_grad = False
        else:
            # Enable finetuning
            for param in self.vision_encoder.parameters():
                param.requires_grad = True

            # Optionally freeze early layers
            if self.freeze_layers is not None:
                self._freeze_early_layers(self.freeze_layers)

    def _freeze_early_layers(self, num_layers: int):
        """Freeze the first num_layers transformer layers."""
        if hasattr(self.vision_encoder, 'encoder'):
            encoder = self.vision_encoder.encoder
            if hasattr(encoder, 'layer'):
                # BERT-style layers
                for i, layer in enumerate(encoder.layer):
                    if i < num_layers:
                        for param in layer.parameters():
                            param.requires_grad = False
            elif hasattr(encoder, 'layers'):
                # Alternative structure
                for i, layer in enumerate(encoder.layers):
                    if i < num_layers:
                        for param in layer.parameters():
                            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through image encoder.

        Args:
            x: Input images [batch_size, 3, H, W]

        Returns:
            Image features [batch_size, feature_dim]
        """
        outputs = self.vision_encoder(pixel_values=x)

        if hasattr(outputs, 'pooler_output'):
            features = outputs.pooler_output
        elif hasattr(outputs, 'last_hidden_state'):
            # Use CLS token or mean pooling
            features = outputs.last_hidden_state[:, 0]  # CLS token
        else:
            features = outputs[0][:, 0]  # Fallback

        # Ensure features are normalized
        features = features / features.norm(dim=-1, keepdim=True)

        return features

    def get_feature_dim(self) -> int:
        """Get output feature dimension."""
        return self.feature_dim


class CustomEncoder(nn.Module):
    """Custom image encoder based on standard architectures."""

    def __init__(
        self,
        backbone: str = "resnet50",
        pretrained: bool = True,
        finetune: bool = False,
        feature_dim: int = 512
    ):
        """
        Args:
            backbone: Backbone architecture (resnet50, efficientnet_b0, etc.)
            pretrained: Whether to use pretrained weights
            finetune: Whether to allow finetuning
            feature_dim: Output feature dimension
        """
        super().__init__()
        self.backbone_name = backbone
        self.pretrained = pretrained
        self.finetune = finetune
        self.feature_dim = feature_dim

        # Load backbone
        self._load_backbone()

        # Add projection head
        self.projection = nn.Linear(self.backbone_out_dim, feature_dim)

        # Setup finetuning
        self._setup_finetuning()

    def _load_backbone(self):
        """Load backbone model."""
        import torchvision.models as models

        if self.backbone_name.startswith("resnet"):
            if self.backbone_name == "resnet50":
                self.backbone = models.resnet50(pretrained=self.pretrained)
                self.backbone_out_dim = 2048
            elif self.backbone_name == "resnet18":
                self.backbone = models.resnet18(pretrained=self.pretrained)
                self.backbone_out_dim = 512
            else:
                raise ValueError(f"Unsupported ResNet variant: {self.backbone_name}")

            # Remove classification head
            self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])

        elif self.backbone_name.startswith("efficientnet"):
            try:
                import timm
                self.backbone = timm.create_model(
                    self.backbone_name,
                    pretrained=self.pretrained,
                    num_classes=0  # Remove head
                )
                self.backbone_out_dim = self.backbone.num_features
            except ImportError:
                raise ImportError("timm library required for EfficientNet models")

        else:
            raise ValueError(f"Unsupported backbone: {self.backbone_name}")

    def _setup_finetuning(self):
        """Setup finetuning."""
        if not self.finetune:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through encoder.

        Args:
            x: Input images [batch_size, 3, H, W]

        Returns:
            Image features [batch_size, feature_dim]
        """
        # Extract features
        features = self.backbone(x)

        # Flatten if needed
        if features.dim() > 2:
            features = features.view(features.size(0), -1)

        # Project to target dimension
        features = self.projection(features)

        # Normalize
        features = features / features.norm(dim=-1, keepdim=True)

        return features

    def get_feature_dim(self) -> int:
        """Get output feature dimension."""
        return self.feature_dim


def create_encoder(
    encoder_type: str,
    config: Dict[str, Any]
) -> nn.Module:
    """
    Factory function to create encoders from config.

    Args:
        encoder_type: Type of encoder ('clip', 'biomedclip', 'custom')
        config: Configuration dictionary

    Returns:
        Image encoder module
    """
    if encoder_type.lower() == "clip":
        return CLIPEncoder(
            model_name=config.get("model_name", "ViT-L/14"),
            pretrained=config.get("pretrained", True),
            finetune=config.get("finetune", False),
            freeze_layers=config.get("freeze_layers", None)
        )

    elif encoder_type.lower() == "biomedclip":
        return BioMedCLIPEncoder(
            model_name=config.get("model_name", "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"),
            pretrained=config.get("pretrained", True),
            finetune=config.get("finetune", False),
            freeze_layers=config.get("freeze_layers", None)
        )

    elif encoder_type.lower() == "custom":
        return CustomEncoder(
            backbone=config.get("backbone", "resnet50"),
            pretrained=config.get("pretrained", True),
            finetune=config.get("finetune", False),
            feature_dim=config.get("feature_dim", 512)
        )

    else:
        raise ValueError(f"Unknown encoder type: {encoder_type}")


def get_encoder_feature_dim(encoder: nn.Module) -> int:
    """Get feature dimension from encoder."""
    if hasattr(encoder, 'get_feature_dim'):
        return encoder.get_feature_dim()
    elif hasattr(encoder, 'feature_dim'):
        return encoder.feature_dim
    else:
        # Try to infer from dummy forward pass
        dummy_input = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            dummy_output = encoder(dummy_input)
        return dummy_output.shape[-1]