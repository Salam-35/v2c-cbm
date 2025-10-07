"""Visualization utilities for V2C-CBM."""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Any


class CBMVisualizer:
    """Visualizer for CBM results."""

    def __init__(self, concept_names: Optional[List[str]] = None):
        self.concept_names = concept_names

    def plot_concept_activations(
        self,
        concept_probs: np.ndarray,
        class_labels: np.ndarray,
        save_path: Optional[str] = None
    ):
        """Plot concept activation heatmap by class."""
        plt.figure(figsize=(12, 8))

        # Average by class
        unique_classes = np.unique(class_labels)
        class_concepts = []

        for cls in unique_classes:
            mask = class_labels == cls
            class_avg = np.mean(concept_probs[mask], axis=0)
            class_concepts.append(class_avg)

        class_concepts = np.array(class_concepts)

        sns.heatmap(
            class_concepts,
            xticklabels=self.concept_names or range(concept_probs.shape[1]),
            yticklabels=[f"Class {i}" for i in unique_classes],
            cmap="RdYlBu_r",
            center=0.5
        )

        plt.title("Concept Activations by Class")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path)
        plt.show()

    def plot_metrics_comparison(
        self,
        metrics: Dict[str, float],
        save_path: Optional[str] = None
    ):
        """Plot metrics comparison."""
        concept_metrics = {k: v for k, v in metrics.items() if k.startswith("concept_")}

        if concept_metrics:
            plt.figure(figsize=(10, 6))

            metric_names = list(concept_metrics.keys())
            metric_values = list(concept_metrics.values())

            plt.bar(range(len(metric_names)), metric_values)
            plt.xticks(range(len(metric_names)), metric_names, rotation=45)
            plt.ylabel("Value")
            plt.title("Concept Metrics")
            plt.tight_layout()

            if save_path:
                plt.savefig(save_path)
            plt.show()