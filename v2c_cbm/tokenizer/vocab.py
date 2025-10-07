"""Vocabulary builder for V2C tokenizer."""

import json
import re
from typing import Dict, List, Set, Tuple
import numpy as np


class VocabularyBuilder:
    """Build concept vocabulary from class-to-concept mappings."""

    def __init__(self, min_frequency: int = 1, max_concepts: int = None):
        """
        Args:
            min_frequency: Minimum frequency for concept to be included
            max_concepts: Maximum number of concepts to keep
        """
        self.min_frequency = min_frequency
        self.max_concepts = max_concepts
        self.concept_counts = {}
        self.concept_to_classes = {}

    def add_class_concepts(self, class_name: str, concepts: List[str]):
        """
        Add concepts for a class.

        Args:
            class_name: Name of the class
            concepts: List of concept strings
        """
        for concept in concepts:
            # Clean and normalize concept
            clean_concept = self._clean_concept(concept)
            if clean_concept:
                # Update counts
                self.concept_counts[clean_concept] = \
                    self.concept_counts.get(clean_concept, 0) + 1

                # Track which classes use this concept
                if clean_concept not in self.concept_to_classes:
                    self.concept_to_classes[clean_concept] = set()
                self.concept_to_classes[clean_concept].add(class_name)

    def build_from_json(self, json_path: str) -> Tuple[List[str], Dict[str, List[str]]]:
        """
        Build vocabulary from class-to-concepts JSON file.

        Args:
            json_path: Path to JSON file with class -> concepts mapping

        Returns:
            Tuple of (concept_list, class_to_concepts_dict)
        """
        with open(json_path, 'r') as f:
            class_to_concepts = json.load(f)

        # Add all class concepts
        for class_name, concepts in class_to_concepts.items():
            if isinstance(concepts, list):
                self.add_class_concepts(class_name, concepts)
            elif isinstance(concepts, dict):
                # Handle nested structure
                concept_list = []
                for key, value in concepts.items():
                    if isinstance(value, list):
                        concept_list.extend(value)
                    else:
                        concept_list.append(str(value))
                self.add_class_concepts(class_name, concept_list)

        return self.finalize_vocabulary()

    def finalize_vocabulary(self) -> Tuple[List[str], Dict[str, List[str]]]:
        """
        Finalize vocabulary by applying filters and sorting.

        Returns:
            Tuple of (final_concept_list, class_to_concepts_dict)
        """
        # Filter by frequency
        filtered_concepts = {
            concept: count for concept, count in self.concept_counts.items()
            if count >= self.min_frequency
        }

        # Sort by frequency (descending) and then alphabetically
        sorted_concepts = sorted(
            filtered_concepts.items(),
            key=lambda x: (-x[1], x[0])
        )

        # Apply max_concepts limit
        if self.max_concepts:
            sorted_concepts = sorted_concepts[:self.max_concepts]

        # Extract final concept list
        final_concepts = [concept for concept, _ in sorted_concepts]

        # Build class-to-concepts mapping with final vocabulary
        class_to_concepts = {}
        for concept in final_concepts:
            for class_name in self.concept_to_classes[concept]:
                if class_name not in class_to_concepts:
                    class_to_concepts[class_name] = []
                class_to_concepts[class_name].append(concept)

        return final_concepts, class_to_concepts

    def _clean_concept(self, concept: str) -> str:
        """
        Clean and normalize concept string.

        Args:
            concept: Raw concept string

        Returns:
            Cleaned concept string
        """
        if not concept or not isinstance(concept, str):
            return ""

        # Convert to lowercase
        clean = concept.lower().strip()

        # Remove special characters and normalize spaces
        clean = re.sub(r'[^\w\s-]', ' ', clean)
        clean = re.sub(r'\s+', ' ', clean)
        clean = clean.strip()

        # Remove very short concepts
        if len(clean) < 2:
            return ""

        # Remove stop words and common non-informative terms
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to',
            'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be',
            'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
            'will', 'would', 'could', 'should', 'may', 'might', 'can',
            'this', 'that', 'these', 'those', 'it', 'its', 'they', 'them'
        }

        words = clean.split()
        filtered_words = [w for w in words if w not in stop_words]

        if not filtered_words:
            return ""

        return ' '.join(filtered_words)

    def get_statistics(self) -> Dict:
        """Get vocabulary statistics."""
        return {
            'total_concepts': len(self.concept_counts),
            'total_classes': len(set().union(*self.concept_to_classes.values())),
            'avg_concepts_per_class': np.mean([
                len(classes) for classes in self.concept_to_classes.values()
            ]),
            'most_frequent_concepts': sorted(
                self.concept_counts.items(),
                key=lambda x: x[1],
                reverse=True
            )[:10],
            'concept_frequency_stats': {
                'min': min(self.concept_counts.values()) if self.concept_counts else 0,
                'max': max(self.concept_counts.values()) if self.concept_counts else 0,
                'mean': np.mean(list(self.concept_counts.values())) if self.concept_counts else 0,
                'std': np.std(list(self.concept_counts.values())) if self.concept_counts else 0
            }
        }


def create_concept_to_class_matrix(
    concept_list: List[str],
    class_to_concepts: Dict[str, List[str]],
    class_names: List[str]
) -> np.ndarray:
    """
    Create binary concept-to-class matrix.

    Args:
        concept_list: List of all concepts
        class_to_concepts: Mapping from class names to their concepts
        class_names: Ordered list of class names

    Returns:
        Binary matrix of shape [num_concepts, num_classes]
    """
    num_concepts = len(concept_list)
    num_classes = len(class_names)

    # Create concept to index mapping
    concept_to_idx = {concept: idx for idx, concept in enumerate(concept_list)}
    class_to_idx = {class_name: idx for idx, class_name in enumerate(class_names)}

    # Initialize matrix
    concept2cls_matrix = np.zeros((num_concepts, num_classes), dtype=np.float32)

    # Fill matrix
    for class_name, concepts in class_to_concepts.items():
        if class_name in class_to_idx:
            class_idx = class_to_idx[class_name]
            for concept in concepts:
                if concept in concept_to_idx:
                    concept_idx = concept_to_idx[concept]
                    concept2cls_matrix[concept_idx, class_idx] = 1.0

    return concept2cls_matrix


def normalize_concept_priors(
    concept2cls_matrix: np.ndarray,
    groups: List[List[int]] = None,
    normalization: str = "class"
) -> np.ndarray:
    """
    Normalize concept-to-class matrix to create priors.

    Args:
        concept2cls_matrix: Binary concept-to-class matrix
        groups: List of mutually exclusive concept groups
        normalization: 'class', 'concept', or 'global'

    Returns:
        Normalized prior matrix
    """
    priors = concept2cls_matrix.copy().astype(np.float32)

    if normalization == "class":
        # Normalize per class (each class sums to 1)
        class_sums = priors.sum(axis=0, keepdims=True)
        class_sums = np.where(class_sums == 0, 1, class_sums)
        priors = priors / class_sums

    elif normalization == "concept":
        # Normalize per concept (each concept sums to 1 across classes)
        concept_sums = priors.sum(axis=1, keepdims=True)
        concept_sums = np.where(concept_sums == 0, 1, concept_sums)
        priors = priors / concept_sums

    elif normalization == "global":
        # Global normalization
        total_sum = priors.sum()
        if total_sum > 0:
            priors = priors / total_sum

    # Apply group-wise normalization for mutually exclusive groups
    if groups:
        for group in groups:
            group_indices = np.array(group)
            if len(group_indices) > 1:
                # Normalize within group per class
                for class_idx in range(priors.shape[1]):
                    group_sum = priors[group_indices, class_idx].sum()
                    if group_sum > 0:
                        priors[group_indices, class_idx] /= group_sum

    return priors