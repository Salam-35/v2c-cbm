"""Main V2C tokenizer implementation."""

import json
import os
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn

from .vocab import VocabularyBuilder, create_concept_to_class_matrix, normalize_concept_priors
from .filter import ConceptFilter, create_filter_from_config
from .quantizer import ConceptQuantizer, create_quantizer_from_config


class V2CTokenizer:
    """
    Vision-to-Concept (V2C) tokenizer for generating concept vocabularies
    and text embeddings from class-to-concept mappings.
    """

    def __init__(
        self,
        text_encoder: Optional[nn.Module] = None,
        prompt_template: str = "a photo of {}",
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Args:
            text_encoder: Text encoder model (CLIP/BioMedCLIP text encoder)
            prompt_template: Template for concept text prompts
            device: Device for computations
        """
        self.text_encoder = text_encoder
        self.prompt_template = prompt_template
        self.device = device

        # Vocabulary components
        self.concepts_raw = None
        self.concept2cls = None
        self.cls_names = None
        self.concept_text_emb = None
        self.concept_priors = None

        # Processing components
        self.vocab_builder = None
        self.concept_filter = None
        self.quantizer = None

        # Metadata
        self.groups = []  # Mutually exclusive concept groups
        self.is_fitted = False

    def build_from_json(
        self,
        json_path: str,
        filter_config: Optional[Dict] = None,
        quantizer_config: Optional[Dict] = None,
        groups_config: Optional[Dict] = None,
        class_names: Optional[List[str]] = None
    ) -> Dict[str, np.ndarray]:
        """
        Build tokenizer from class-to-concepts JSON file.

        Args:
            json_path: Path to JSON file with class -> concepts mapping
            filter_config: Configuration for concept filtering
            quantizer_config: Configuration for concept quantization
            groups_config: Configuration for mutually exclusive groups
            class_names: Optional ordered list of class names

        Returns:
            Dictionary with all tokenizer artifacts
        """
        # Initialize components
        self.vocab_builder = VocabularyBuilder()

        if filter_config:
            self.concept_filter = create_filter_from_config(filter_config)
        else:
            self.concept_filter = ConceptFilter()

        if quantizer_config:
            self.quantizer = create_quantizer_from_config(quantizer_config)

        # Build vocabulary
        concepts, class_to_concepts = self.vocab_builder.build_from_json(json_path)

        # Apply filtering
        if self.concept_filter:
            concepts, concept_frequencies, concept_to_classes = self.concept_filter.filter_concepts(
                concepts,
                self.vocab_builder.concept_counts,
                self.vocab_builder.concept_to_classes
            )

        # Store concepts
        self.concepts_raw = np.array(concepts, dtype=object)

        # Determine class names
        if class_names is None:
            if class_to_concepts:
                class_names = sorted(list(class_to_concepts.keys()))
            else:
                raise ValueError("Class names must be provided if not in JSON")

        self.cls_names = np.array(class_names, dtype=object)

        # Create concept-to-class matrix
        self.concept2cls = create_concept_to_class_matrix(
            concepts, class_to_concepts, class_names
        )

        # Load mutually exclusive groups
        if groups_config:
            self._load_groups(groups_config)

        # Normalize to create priors
        self.concept_priors = normalize_concept_priors(
            self.concept2cls,
            groups=self.groups,
            normalization="class"
        )

        # Generate text embeddings
        if self.text_encoder is not None:
            self.concept_text_emb = self._generate_text_embeddings()

        self.is_fitted = True

        return self.get_artifacts()

    def _load_groups(self, groups_config: Dict):
        """Load mutually exclusive concept groups."""
        if isinstance(groups_config, dict) and "groups" in groups_config:
            self.groups = groups_config["groups"]
        elif isinstance(groups_config, list):
            self.groups = groups_config
        else:
            # Try to load from file
            if isinstance(groups_config, str) and os.path.exists(groups_config):
                if groups_config.endswith('.json'):
                    with open(groups_config, 'r') as f:
                        data = json.load(f)
                    self.groups = data.get("groups", [])
                elif groups_config.endswith('.yaml') or groups_config.endswith('.yml'):
                    try:
                        import yaml
                        with open(groups_config, 'r') as f:
                            data = yaml.safe_load(f)
                        self.groups = data.get("groups", [])
                    except ImportError:
                        print("PyYAML not available, skipping YAML groups file")

    def _generate_text_embeddings(self) -> np.ndarray:
        """Generate text embeddings for concepts."""
        if self.text_encoder is None:
            raise ValueError("Text encoder required for embedding generation")

        self.text_encoder.eval()
        embeddings = []

        with torch.no_grad():
            for concept in self.concepts_raw:
                # Format concept with prompt template
                if self.prompt_template:
                    text = self.prompt_template.format(concept)
                else:
                    text = concept

                # Tokenize and encode
                if hasattr(self.text_encoder, 'encode_text'):
                    # CLIP-style interface
                    if hasattr(self.text_encoder, 'tokenizer'):
                        tokens = self.text_encoder.tokenizer([text]).to(self.device)
                        embedding = self.text_encoder.encode_text(tokens)
                    else:
                        # Assume pre-tokenized input
                        embedding = self.text_encoder.encode_text(text)
                else:
                    # Generic forward pass
                    embedding = self.text_encoder(text)

                # Normalize embedding
                if embedding.dim() > 1:
                    embedding = embedding.mean(dim=0)
                embedding = embedding / embedding.norm(dim=-1, keepdim=True)

                embeddings.append(embedding.cpu().numpy())

        return np.stack(embeddings, axis=0)

    def save_artifacts(self, save_dir: str):
        """Save tokenizer artifacts to directory."""
        os.makedirs(save_dir, exist_ok=True)

        artifacts = self.get_artifacts()
        for name, array in artifacts.items():
            if array is not None:
                np.save(os.path.join(save_dir, f"{name}.npy"), array)

        # Save metadata
        metadata = {
            "num_concepts": len(self.concepts_raw) if self.concepts_raw is not None else 0,
            "num_classes": len(self.cls_names) if self.cls_names is not None else 0,
            "groups": self.groups,
            "prompt_template": self.prompt_template,
            "is_fitted": self.is_fitted
        }

        with open(os.path.join(save_dir, "metadata.json"), 'w') as f:
            json.dump(metadata, f, indent=2)

    def load_artifacts(self, load_dir: str):
        """Load tokenizer artifacts from directory."""
        # Load arrays
        artifacts = ["concepts_raw", "concept2cls", "cls_names", "concept_text_emb"]
        for name in artifacts:
            path = os.path.join(load_dir, f"{name}.npy")
            if os.path.exists(path):
                setattr(self, name, np.load(path, allow_pickle=True))

        # Load priors if available
        priors_path = os.path.join(load_dir, "concept_priors.npy")
        if os.path.exists(priors_path):
            self.concept_priors = np.load(priors_path)
        elif self.concept2cls is not None:
            # Recompute priors
            self.concept_priors = normalize_concept_priors(self.concept2cls)

        # Load metadata
        metadata_path = os.path.join(load_dir, "metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            self.groups = metadata.get("groups", [])
            self.prompt_template = metadata.get("prompt_template", "a photo of {}")
            self.is_fitted = metadata.get("is_fitted", False)

    def get_artifacts(self) -> Dict[str, np.ndarray]:
        """Get all tokenizer artifacts."""
        return {
            "concepts_raw": self.concepts_raw,
            "concept2cls": self.concept2cls,
            "cls_names": self.cls_names,
            "concept_text_emb": self.concept_text_emb,
            "concept_priors": self.concept_priors
        }

    def get_concept_priors(self, class_labels: Union[torch.Tensor, np.ndarray]) -> torch.Tensor:
        """
        Get concept priors for given class labels.

        Args:
            class_labels: Class labels [batch_size]

        Returns:
            Concept priors [batch_size, num_concepts]
        """
        if self.concept_priors is None:
            raise ValueError("Concept priors not available")

        if isinstance(class_labels, np.ndarray):
            class_labels = torch.from_numpy(class_labels)

        # Fetch priors for each class
        priors = torch.from_numpy(self.concept_priors).to(class_labels.device)
        batch_priors = priors[:, class_labels].T  # [batch_size, num_concepts]

        return batch_priors

    def get_concept_groups_mask(self) -> torch.Tensor:
        """
        Get mask for mutually exclusive concept groups.

        Returns:
            Boolean mask [num_concepts] where True indicates grouped concepts
        """
        if not self.groups or self.concepts_raw is None:
            return torch.zeros(len(self.concepts_raw), dtype=torch.bool)

        mask = torch.zeros(len(self.concepts_raw), dtype=torch.bool)
        for group in self.groups:
            for idx in group:
                if 0 <= idx < len(self.concepts_raw):
                    mask[idx] = True

        return mask

    def get_statistics(self) -> Dict:
        """Get tokenizer statistics."""
        if not self.is_fitted:
            return {"status": "not_fitted"}

        stats = {
            "num_concepts": len(self.concepts_raw) if self.concepts_raw is not None else 0,
            "num_classes": len(self.cls_names) if self.cls_names is not None else 0,
            "num_groups": len(self.groups),
            "has_text_embeddings": self.concept_text_emb is not None,
            "has_priors": self.concept_priors is not None
        }

        if self.concept2cls is not None:
            stats.update({
                "concepts_per_class": {
                    "mean": float(self.concept2cls.sum(axis=0).mean()),
                    "std": float(self.concept2cls.sum(axis=0).std()),
                    "min": int(self.concept2cls.sum(axis=0).min()),
                    "max": int(self.concept2cls.sum(axis=0).max())
                },
                "classes_per_concept": {
                    "mean": float(self.concept2cls.sum(axis=1).mean()),
                    "std": float(self.concept2cls.sum(axis=1).std()),
                    "min": int(self.concept2cls.sum(axis=1).min()),
                    "max": int(self.concept2cls.sum(axis=1).max())
                }
            })

        return stats


def create_tokenizer_from_config(
    config: Dict,
    text_encoder: Optional[nn.Module] = None
) -> V2CTokenizer:
    """
    Create V2C tokenizer from configuration.

    Args:
        config: Configuration dictionary
        text_encoder: Optional text encoder

    Returns:
        V2CTokenizer instance
    """
    tokenizer_config = config.get("tokenizer", {})

    return V2CTokenizer(
        text_encoder=text_encoder,
        prompt_template=tokenizer_config.get("prompt_template", "a photo of {}"),
        device=config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    )