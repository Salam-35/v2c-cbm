"""Evaluator for V2C-CBM models."""

import torch
from typing import Dict, Optional, Any
from torch.utils.data import DataLoader

from .metrics import compute_metrics, compute_reliability_metrics


class CBMEvaluator:
    """Evaluator for CBM models."""

    def __init__(self, model: torch.nn.Module, device: str = "cuda"):
        self.model = model
        self.device = device

    def evaluate(
        self,
        dataloader: DataLoader,
        return_predictions: bool = False
    ) -> Dict[str, Any]:
        """Evaluate model on dataset."""
        self.model.eval()
        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for batch in dataloader:
                # Move to device
                batch = {k: v.to(self.device) if torch.is_tensor(v) else v
                        for k, v in batch.items()}

                # Forward pass
                outputs = self.model(batch["image"], return_aux=True)

                # Collect predictions
                predictions = {
                    "class_probs": outputs["class_probs"].cpu(),
                    "concept_probs": outputs["concept_probs"].cpu()
                }
                all_predictions.append(predictions)

                # Collect targets
                targets = {
                    "class_labels": batch["class_labels"].cpu(),
                    "concept_labels": batch.get("concept_labels"),
                    "concept_mask": batch.get("concept_mask")
                }
                if targets["concept_labels"] is not None:
                    targets["concept_labels"] = targets["concept_labels"].cpu()
                if targets["concept_mask"] is not None:
                    targets["concept_mask"] = targets["concept_mask"].cpu()
                all_targets.append(targets)

        # Concatenate all results
        final_predictions = {}
        final_targets = {}

        for key in all_predictions[0].keys():
            final_predictions[key] = torch.cat([p[key] for p in all_predictions])

        for key in all_targets[0].keys():
            if all_targets[0][key] is not None:
                final_targets[key] = torch.cat([t[key] for t in all_targets])

        # Compute metrics
        metrics = compute_metrics(final_predictions, final_targets)
        reliability_metrics = compute_reliability_metrics(final_predictions, final_targets)
        metrics.update(reliability_metrics)

        if return_predictions:
            return metrics, final_predictions, final_targets
        return metrics