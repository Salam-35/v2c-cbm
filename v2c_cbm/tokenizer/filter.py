"""Concept filtering for V2C tokenizer."""

import numpy as np
from typing import List, Dict, Set, Tuple, Optional
import re
from collections import Counter


class ConceptFilter:
    """Filter and refine concept vocabularies."""

    def __init__(
        self,
        min_frequency: int = 2,
        max_concepts: int = None,
        min_classes_per_concept: int = 1,
        max_classes_per_concept: int = None,
        remove_stopwords: bool = True,
        remove_duplicates: bool = True,
        similarity_threshold: float = 0.8
    ):
        """
        Args:
            min_frequency: Minimum frequency across classes
            max_concepts: Maximum number of concepts to keep
            min_classes_per_concept: Minimum classes per concept
            max_classes_per_concept: Maximum classes per concept
            remove_stopwords: Whether to remove stop words
            remove_duplicates: Whether to remove near-duplicate concepts
            similarity_threshold: Threshold for duplicate detection
        """
        self.min_frequency = min_frequency
        self.max_concepts = max_concepts
        self.min_classes_per_concept = min_classes_per_concept
        self.max_classes_per_concept = max_classes_per_concept
        self.remove_stopwords = remove_stopwords
        self.remove_duplicates = remove_duplicates
        self.similarity_threshold = similarity_threshold

        # Define stop words and common non-informative terms
        self.stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to',
            'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be',
            'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
            'will', 'would', 'could', 'should', 'may', 'might', 'can',
            'this', 'that', 'these', 'those', 'it', 'its', 'they', 'them',
            'very', 'quite', 'some', 'many', 'much', 'most', 'more', 'less',
            'little', 'few', 'several', 'all', 'any', 'each', 'every',
            'both', 'either', 'neither', 'not', 'no', 'yes', 'true', 'false'
        }

        # Common non-informative patterns
        self.filter_patterns = [
            r'^(image|picture|photo|figure)$',
            r'^(color|colour|size|shape)$',
            r'^(type|kind|sort|class)$',
            r'^(has|have|with|without)$',
            r'^(good|bad|nice|poor|quality)$',
            r'^\d+$',  # Pure numbers
            r'^[a-z]$',  # Single letters
        ]

    def filter_concepts(
        self,
        concept_list: List[str],
        concept_frequencies: Dict[str, int],
        concept_to_classes: Dict[str, Set[str]]
    ) -> Tuple[List[str], Dict[str, int], Dict[str, Set[str]]]:
        """
        Apply all filters to concept list.

        Args:
            concept_list: List of concepts
            concept_frequencies: Concept frequency counts
            concept_to_classes: Mapping from concepts to classes

        Returns:
            Filtered concepts, frequencies, and class mappings
        """
        # Start with all concepts
        filtered_concepts = set(concept_list)

        # Apply frequency filter
        if self.min_frequency > 1:
            filtered_concepts = {
                concept for concept in filtered_concepts
                if concept_frequencies.get(concept, 0) >= self.min_frequency
            }

        # Apply class count filters
        if self.min_classes_per_concept > 1:
            filtered_concepts = {
                concept for concept in filtered_concepts
                if len(concept_to_classes.get(concept, set())) >= self.min_classes_per_concept
            }

        if self.max_classes_per_concept is not None:
            filtered_concepts = {
                concept for concept in filtered_concepts
                if len(concept_to_classes.get(concept, set())) <= self.max_classes_per_concept
            }

        # Apply content-based filters
        if self.remove_stopwords:
            filtered_concepts = self._remove_stopwords(filtered_concepts)

        filtered_concepts = self._remove_uninformative_patterns(filtered_concepts)

        # Remove duplicates
        if self.remove_duplicates:
            filtered_concepts = self._remove_duplicates(
                list(filtered_concepts),
                concept_frequencies
            )

        # Apply max concepts limit
        if self.max_concepts and len(filtered_concepts) > self.max_concepts:
            # Sort by frequency and take top concepts
            sorted_concepts = sorted(
                filtered_concepts,
                key=lambda x: concept_frequencies.get(x, 0),
                reverse=True
            )
            filtered_concepts = set(sorted_concepts[:self.max_concepts])

        # Create filtered outputs
        final_concept_list = sorted(list(filtered_concepts))
        filtered_frequencies = {
            concept: concept_frequencies[concept]
            for concept in final_concept_list
            if concept in concept_frequencies
        }
        filtered_class_mappings = {
            concept: concept_to_classes[concept]
            for concept in final_concept_list
            if concept in concept_to_classes
        }

        return final_concept_list, filtered_frequencies, filtered_class_mappings

    def _remove_stopwords(self, concepts: Set[str]) -> Set[str]:
        """Remove stop words from concept set."""
        filtered = set()
        for concept in concepts:
            words = concept.lower().split()
            filtered_words = [w for w in words if w not in self.stop_words]
            if filtered_words:
                filtered_concept = ' '.join(filtered_words)
                if len(filtered_concept) > 1:  # Keep concepts with meaningful length
                    filtered.add(filtered_concept)
        return filtered

    def _remove_uninformative_patterns(self, concepts: Set[str]) -> Set[str]:
        """Remove concepts matching uninformative patterns."""
        filtered = set()
        for concept in concepts:
            is_informative = True
            for pattern in self.filter_patterns:
                if re.match(pattern, concept.lower()):
                    is_informative = False
                    break
            if is_informative:
                filtered.add(concept)
        return filtered

    def _remove_duplicates(
        self,
        concepts: List[str],
        concept_frequencies: Dict[str, int]
    ) -> Set[str]:
        """Remove near-duplicate concepts."""
        if not concepts:
            return set()

        # Sort by frequency (descending) to prioritize keeping frequent concepts
        sorted_concepts = sorted(
            concepts,
            key=lambda x: concept_frequencies.get(x, 0),
            reverse=True
        )

        filtered = []
        for concept in sorted_concepts:
            is_duplicate = False
            for existing in filtered:
                similarity = self._compute_similarity(concept, existing)
                if similarity >= self.similarity_threshold:
                    is_duplicate = True
                    break
            if not is_duplicate:
                filtered.append(concept)

        return set(filtered)

    def _compute_similarity(self, concept1: str, concept2: str) -> float:
        """Compute similarity between two concepts."""
        # Simple word-level Jaccard similarity
        words1 = set(concept1.lower().split())
        words2 = set(concept2.lower().split())

        if not words1 or not words2:
            return 0.0

        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))

        return intersection / union if union > 0 else 0.0

    def get_concept_statistics(
        self,
        concept_list: List[str],
        concept_frequencies: Dict[str, int],
        concept_to_classes: Dict[str, Set[str]]
    ) -> Dict:
        """Get statistics about concept distribution."""
        if not concept_list:
            return {}

        frequencies = [concept_frequencies.get(c, 0) for c in concept_list]
        class_counts = [len(concept_to_classes.get(c, set())) for c in concept_list]

        return {
            'num_concepts': len(concept_list),
            'frequency_stats': {
                'min': min(frequencies) if frequencies else 0,
                'max': max(frequencies) if frequencies else 0,
                'mean': np.mean(frequencies) if frequencies else 0,
                'std': np.std(frequencies) if frequencies else 0,
                'median': np.median(frequencies) if frequencies else 0
            },
            'class_coverage_stats': {
                'min_classes': min(class_counts) if class_counts else 0,
                'max_classes': max(class_counts) if class_counts else 0,
                'mean_classes': np.mean(class_counts) if class_counts else 0,
                'std_classes': np.std(class_counts) if class_counts else 0
            },
            'concept_length_stats': {
                'min_length': min(len(c.split()) for c in concept_list) if concept_list else 0,
                'max_length': max(len(c.split()) for c in concept_list) if concept_list else 0,
                'mean_length': np.mean([len(c.split()) for c in concept_list]) if concept_list else 0
            }
        }


class SpecializedConceptFilter:
    """Specialized filters for different domains."""

    @staticmethod
    def get_medical_filter() -> ConceptFilter:
        """Get filter optimized for medical concepts."""
        medical_filter = ConceptFilter(
            min_frequency=2,
            max_concepts=500,
            min_classes_per_concept=1,
            remove_stopwords=True,
            remove_duplicates=True,
            similarity_threshold=0.85
        )

        # Add medical-specific stop words
        medical_stopwords = {
            'patient', 'diagnosis', 'symptom', 'condition', 'disease',
            'medical', 'clinical', 'treatment', 'therapy', 'medicine'
        }
        medical_filter.stop_words.update(medical_stopwords)

        return medical_filter

    @staticmethod
    def get_natural_image_filter() -> ConceptFilter:
        """Get filter optimized for natural image concepts."""
        return ConceptFilter(
            min_frequency=3,
            max_concepts=1000,
            min_classes_per_concept=2,
            remove_stopwords=True,
            remove_duplicates=True,
            similarity_threshold=0.8
        )

    @staticmethod
    def get_fine_grained_filter() -> ConceptFilter:
        """Get filter for fine-grained classification."""
        return ConceptFilter(
            min_frequency=1,
            max_concepts=2000,
            min_classes_per_concept=1,
            remove_stopwords=False,  # Keep more specific terms
            remove_duplicates=True,
            similarity_threshold=0.9  # More strict duplicate removal
        )


def create_filter_from_config(config: Dict) -> ConceptFilter:
    """
    Create concept filter from configuration.

    Args:
        config: Configuration dictionary

    Returns:
        ConceptFilter instance
    """
    filter_config = config.get("concept_filter", {})
    domain = config.get("domain", "general")

    # Use specialized filters for known domains
    if domain == "medical":
        return SpecializedConceptFilter.get_medical_filter()
    elif domain == "natural":
        return SpecializedConceptFilter.get_natural_image_filter()
    elif domain == "fine_grained":
        return SpecializedConceptFilter.get_fine_grained_filter()
    else:
        # General filter from config
        return ConceptFilter(
            min_frequency=filter_config.get("min_frequency", 2),
            max_concepts=filter_config.get("max_concepts", None),
            min_classes_per_concept=filter_config.get("min_classes_per_concept", 1),
            max_classes_per_concept=filter_config.get("max_classes_per_concept", None),
            remove_stopwords=filter_config.get("remove_stopwords", True),
            remove_duplicates=filter_config.get("remove_duplicates", True),
            similarity_threshold=filter_config.get("similarity_threshold", 0.8)
        )