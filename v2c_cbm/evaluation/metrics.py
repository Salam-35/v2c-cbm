"""Evaluation metrics for V2C-CBM."""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report
)


def compute_metrics(
    predictions: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor]
) -> Dict[str, float]:
    """
    Compute comprehensive evaluation metrics.

    Args:
        predictions: Dictionary with model predictions
        targets: Dictionary with ground truth targets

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