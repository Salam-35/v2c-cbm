"""Evaluation metrics for V2C-CBM."""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Sequence
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report
)


def compute_metrics(
    predictions: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
    include_cbm_metrics: bool = True
) -> Dict[str, float]:
    """
    Compute comprehensive evaluation metrics.

    Args:
        predictions: Dictionary with model predictions
        targets: Dictionary with ground truth targets
        include_cbm_metrics: Whether to compute CBM-specific metrics

    Returns:
        Dictionary with computed metrics
    """
    metrics = {}

    # Class metrics
    if "class_probs" in predictions and "class_labels" in targets:
        class_metrics = compute_class_metrics(
            predictions["class_probs"],
            targets["class_labels"]
        )
        metrics.update(class_metrics)

    # Concept metrics
    if ("concept_probs" in predictions and
        "concept_labels" in targets and
        targets["concept_labels"] is not None):

        concept_mask = targets.get("concept_mask")
        concept_metrics = compute_concept_metrics(
            predictions["concept_probs"],
            targets["concept_labels"],
            concept_mask
        )
        metrics.update(concept_metrics)

    # CBM-specific metrics
    if include_cbm_metrics:
        cbm_metrics = compute_cbm_specific_metrics(predictions, targets)
        metrics.update(cbm_metrics)

        # Reliability metrics
        reliability_metrics = compute_reliability_metrics(predictions, targets)
        metrics.update(reliability_metrics)

    return metrics


def compute_class_metrics(
    class_probs: torch.Tensor,
    class_labels: torch.Tensor
) -> Dict[str, float]:
    """Compute classification metrics."""
    class_preds = torch.argmax(class_probs, dim=1)

    # Convert to numpy
    y_true = class_labels.cpu().numpy()
    y_pred = class_preds.cpu().numpy()
    y_probs = class_probs.cpu().numpy()

    metrics = {}

    # Basic metrics
    metrics["class_accuracy"] = accuracy_score(y_true, y_pred)
    metrics["class_f1_macro"] = f1_score(y_true, y_pred, average='macro', zero_division=0)
    metrics["class_f1_micro"] = f1_score(y_true, y_pred, average='micro', zero_division=0)
    metrics["class_f1_weighted"] = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    metrics["class_precision_macro"] = precision_score(y_true, y_pred, average='macro', zero_division=0)
    metrics["class_recall_macro"] = recall_score(y_true, y_pred, average='macro', zero_division=0)

    # AUC metrics (if more than 2 classes, use macro average)
    try:
        if len(np.unique(y_true)) == 2:
            metrics["class_auc"] = roc_auc_score(y_true, y_probs[:, 1])
        else:
            metrics["class_auc"] = roc_auc_score(y_true, y_probs, multi_class='ovr', average='macro')
    except:
        metrics["class_auc"] = 0.0

    return metrics


def compute_concept_metrics(
    concept_probs: torch.Tensor,
    concept_labels: torch.Tensor,
    concept_mask: Optional[torch.Tensor] = None
) -> Dict[str, float]:
    """Compute concept-level metrics."""
    batch_size, num_concepts = concept_probs.shape

    # Convert to numpy
    probs = concept_probs.cpu().numpy()
    labels = concept_labels.cpu().numpy()

    if concept_mask is not None:
        mask = concept_mask.cpu().numpy()
    else:
        mask = np.ones_like(labels)

    metrics = {}
    per_concept_metrics = {
        'f1': [],
        'auc': [],
        'accuracy': [],
        'precision': [],
        'recall': []
    }

    # Compute per-concept metrics
    for k in range(num_concepts):
        valid_indices = mask[:, k] == 1
        if valid_indices.sum() == 0:
            continue

        k_probs = probs[valid_indices, k]
        k_labels = labels[valid_indices, k]
        k_preds = (k_probs > 0.5).astype(int)

        # Skip if no positive samples
        if len(np.unique(k_labels)) < 2:
            continue

        # F1 score
        f1 = f1_score(k_labels, k_preds, zero_division=0)
        per_concept_metrics['f1'].append(f1)

        # AUC
        try:
            auc = roc_auc_score(k_labels, k_probs)
            per_concept_metrics['auc'].append(auc)
        except:
            per_concept_metrics['auc'].append(0.5)

        # Accuracy
        acc = accuracy_score(k_labels, k_preds)
        per_concept_metrics['accuracy'].append(acc)

        # Precision and Recall
        prec = precision_score(k_labels, k_preds, zero_division=0)
        rec = recall_score(k_labels, k_preds, zero_division=0)
        per_concept_metrics['precision'].append(prec)
        per_concept_metrics['recall'].append(rec)

    # Aggregate metrics
    for metric_name, values in per_concept_metrics.items():
        if values:
            metrics[f"concept_{metric_name}_mean"] = np.mean(values)
            metrics[f"concept_{metric_name}_std"] = np.std(values)
            metrics[f"concept_{metric_name}_min"] = np.min(values)
            metrics[f"concept_{metric_name}_max"] = np.max(values)
        else:
            metrics[f"concept_{metric_name}_mean"] = 0.0
            metrics[f"concept_{metric_name}_std"] = 0.0
            metrics[f"concept_{metric_name}_min"] = 0.0
            metrics[f"concept_{metric_name}_max"] = 0.0

    return metrics


def compute_reliability_metrics(
    predictions: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor]
) -> Dict[str, float]:
    """Compute reliability metrics (GER, FWQ, etc.)."""
    metrics = {}

    if "class_probs" in predictions and "class_labels" in targets:
        class_probs = predictions["class_probs"].cpu().numpy()
        class_labels = targets["class_labels"].cpu().numpy()

        # Confidence
        confidence = np.max(class_probs, axis=1)

        # Correctness
        pred_labels = np.argmax(class_probs, axis=1)
        correctness = (pred_labels == class_labels).astype(float)

        # GER (Generalized Error Rate)
        metrics["ger"] = 1 - np.mean(correctness)

        # FWQ (Fraction of Wrong but Confident predictions)
        confident_mask = confidence > 0.8
        if confident_mask.sum() > 0:
            metrics["fwq"] = 1 - np.mean(correctness[confident_mask])
        else:
            metrics["fwq"] = 0.0

    return metrics


def compute_cbm_specific_metrics(
    predictions: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
    model_output: Optional[Dict[str, torch.Tensor]] = None
) -> Dict[str, float]:
    """
    Compute CBM-specific interpretability metrics.

    Args:
        predictions: Model predictions
        targets: Ground truth targets
        model_output: Raw model output with auxiliary info

    Returns:
        Dictionary with CBM-specific metrics
    """
    metrics = {}

    # Concept completeness score
    if "concept_probs" in predictions:
        concept_probs = predictions["concept_probs"].cpu().numpy()

        # Average concept activation (how many concepts are active)
        concept_activations = (concept_probs > 0.5).mean(axis=1)
        metrics["concept_completeness_mean"] = float(concept_activations.mean())
        metrics["concept_completeness_std"] = float(concept_activations.std())

        # Concept sparsity (how sparse are concept activations)
        metrics["concept_sparsity"] = float(1.0 - concept_activations.mean())

        # Concept entropy (distribution of activations)
        concept_entropy = -(concept_probs * np.log(concept_probs + 1e-8) +
                          (1 - concept_probs) * np.log(1 - concept_probs + 1e-8))
        metrics["concept_entropy_mean"] = float(concept_entropy.mean())

    # Prediction confidence
    if "class_probs" in predictions:
        class_probs = predictions["class_probs"].cpu().numpy()
        max_probs = np.max(class_probs, axis=1)

        metrics["prediction_confidence_mean"] = float(max_probs.mean())
        metrics["prediction_confidence_std"] = float(max_probs.std())

        # Prediction entropy
        class_entropy = -np.sum(class_probs * np.log(class_probs + 1e-8), axis=1)
        metrics["prediction_entropy_mean"] = float(class_entropy.mean())

    # Concept-class alignment (if we have concept labels)
    if "concept_labels" in targets and targets["concept_labels"] is not None:
        concept_labels = targets["concept_labels"].cpu().numpy()
        concept_probs = predictions["concept_probs"].cpu().numpy()
        concept_preds = (concept_probs > 0.5).astype(float)

        # Concept agreement rate
        mask = targets.get("concept_mask")
        if mask is not None:
            mask = mask.cpu().numpy()
            valid_concepts = mask.sum()
            if valid_concepts > 0:
                agreement = ((concept_preds == concept_labels) * mask).sum() / valid_concepts
                metrics["concept_alignment"] = float(agreement)

    return metrics


def format_metrics_table(metrics: Dict[str, float], title: str = "Metrics") -> str:
    """
    Format metrics as a nice table string.

    Args:
        metrics: Dictionary of metrics
        title: Table title

    Returns:
        Formatted string
    """
    lines = []
    lines.append("=" * 70)
    lines.append(f"  {title}")
    lines.append("=" * 70)

    # Group metrics by category
    categories = {
        "Classification": [],
        "Concept": [],
        "Loss": [],
        "CBM-Specific": [],
        "Other": []
    }

    for key, value in sorted(metrics.items()):
        if key.startswith("class_"):
            categories["Classification"].append((key, value))
        elif key.startswith("concept_"):
            categories["Concept"].append((key, value))
        elif key.startswith("loss_"):
            categories["Loss"].append((key, value))
        elif key in ["concept_completeness_mean", "concept_sparsity", "prediction_confidence_mean",
                     "concept_alignment", "concept_entropy_mean", "prediction_entropy_mean"]:
            categories["CBM-Specific"].append((key, value))
        else:
            categories["Other"].append((key, value))

    for category, items in categories.items():
        if items:
            lines.append(f"\n  {category}:")
            lines.append("  " + "-" * 66)
            for key, value in items:
                display_key = key.replace("_", " ").title()
                if isinstance(value, float):
                    lines.append(f"    {display_key:<45} {value:>10.4f}")
                else:
                    lines.append(f"    {display_key:<45} {value:>10}")

    lines.append("=" * 70)
    return "\n".join(lines)


def compute_per_class_report(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Dict[str, float]]:
    """Return sklearn-style per-class report as a dict.

    Keys are string class indices; values contain precision, recall, f1-score, support.
    """
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    # Filter only numeric class entries
    per_class = {k: v for k, v in report.items() if k.isdigit()}
    return per_class


def format_classwise_table(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[Sequence[str]] = None,
    title: str = "Per-class Metrics"
) -> str:
    """Format per-class precision/recall/f1/support as a table string."""
    per_class = compute_per_class_report(y_true, y_pred)
    lines: List[str] = []
    lines.append("-" * 80)
    lines.append(f"  {title}")
    lines.append("-" * 80)
    lines.append(f"    {'Class':<35} {'Prec':>7} {'Rec':>7} {'F1':>7} {'Support':>8}")
    lines.append("    " + "-" * 70)

    for k in sorted(per_class.keys(), key=lambda x: int(x)):
        idx = int(k)
        name = class_names[idx] if class_names is not None and idx < len(class_names) else f"Class {idx}"
        stats = per_class[k]
        prec = float(stats.get('precision', 0.0))
        rec = float(stats.get('recall', 0.0))
        f1 = float(stats.get('f1-score', 0.0))
        support = int(stats.get('support', 0))
        lines.append(f"    {name:<35} {prec:>7.3f} {rec:>7.3f} {f1:>7.3f} {support:>8}")

    lines.append("-" * 80)
    return "\n".join(lines)
