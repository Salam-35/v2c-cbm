**Implementation Overview**
- This document details components implemented in the repository that operationalize or extend the paper’s method. It focuses on the Vision-to-Concept (V2C) tokenizer construction pipeline, integration into the V2C-CBM model, and project-specific features not explicitly covered in the paper.

**Tokenizer Pipeline (V2C)**
- Step 0 — Vocabulary Generation: Builds a base concept vocabulary using common adjective and noun lists and expands with bigrams and trigrams via simple relationships. Outputs `word_list.txt` and `word_list.npy` under per-dataset codebook folders.
  - Code: `code_appendix/step0_generate_word_list.py:1`
  - Inputs: `code_appendix/google_10000_adj_list.txt:1`, `code_appendix/google_10000_noun_list.txt:1`
- Step 1 — Class Name Embeddings: Generates class name text embeddings using CLIP with ImageNet prompt templates; optionally supports few-shot image embeddings for class prototypes.
  - Code: `code_appendix/step1_generate_classname_embedding.py:1`
- Step 2 — Unlabeled Quantization Sets (U^q): Selects unlabeled images per class by scoring ImageNet images against class embeddings; writes ranked per-class image lists to build class-wise U^q.
  - Code: `code_appendix/step2_get_quantification_list_for_each_class.py:1`
- Step 3 — Codebook Generation + Filtering: Computes global codebook text embeddings (for all words) with CLIP, then for each class aggregates nearest-codebook tokens over images in its U^q. Keeps top-K frequent tokens as class-specific concepts and writes `class2concepts_*.json`.
  - Code: `code_appendix/step3_generate_and_filter_codebooks.py:1`
- Orchestration: A convenience shell script wires steps 0→3 for a dataset.
  - Script: `code_appendix/v2c.sh:1`

**Concept Vocabulary Artifacts**
- Prebuilt JSONs for multiple datasets are provided and can be used directly when building tokenizer artifacts for training/evaluation.
  - Artifacts: `concept_vocabulary/class2concepts-*.json:1`
- Build integration: The CLI expects a class-to-concepts JSON and outputs tokenizer artifacts (`concepts_raw`, `cls_names`, `concept2cls`, `concept_priors`, optional text embeddings).
  - Script: `scripts/build_tokenizer.py:1`
  - Tokenizer: `v2c_cbm/tokenizer/v2c.py:1`
  - Priors normalization: `v2c_cbm/tokenizer/vocab.py:186`

**How Tokenizer Artifacts Are Used**
- Model inputs: Concept priors and optional text embeddings feed into the model and loss functions.
  - Model creation: `v2c_cbm/models/cbm.py:379`
  - Projector head (image→concept alignment): `v2c_cbm/models/heads.py:272`
  - KL-to-priors loss uses `concept_priors`: `v2c_cbm/training/losses.py:125`

**Project Extensions Beyond the Paper**
- Grouped-Softmax CBM Head: Supports mutually exclusive concept groups with group-wise softmax and sigmoid for ungrouped concepts.
  - Head: `v2c_cbm/models/heads.py:9`
- Gamma Bias + Entropy Regularization: Adds a learnable bias term `gamma` per concept; its entropy can be penalized via the loss.
  - Head aux: `v2c_cbm/models/heads.py:341`
  - Loss term: `v2c_cbm/training/losses.py:145`
- Bimodal Regularization: Encourages concept probabilities toward 0/1 for sharper concept activations.
  - Loss term: `v2c_cbm/training/losses.py:136`
- KL-to-Priors Modes: Multiple KL computation strategies (batch concept-wise, per-sample class-wise, class-wise over batch) to align predicted concepts with priors.
  - Entry: `v2c_cbm/training/losses.py:125`
- IUAV-IP Penalty: Optional penalty for confident wrong concept predictions (mitigates overconfident errors in concepts).
  - Loss term: `v2c_cbm/training/losses.py:152`
- Reliability Metrics: Generalized error rate (GER) and fraction of wrong but confident (FWQ) for reliability analysis.
  - Metrics: `v2c_cbm/evaluation/metrics.py:165`
- Adaptive CBM Head: Variant with adaptive per-concept thresholds and uncertainty estimation (entropy/margin/variance).
  - Head: `v2c_cbm/models/heads.py:342`
- Projector Options: Dot-product projection with dimension alignment or MLP projector; temperature scaling supported.
  - Projector: `v2c_cbm/models/heads.py:272`, usage in `v2c_cbm/models/cbm.py:57`
- Data Handling: Balanced sampler for class imbalance; dataset/transforms wrappers for supported datasets.
  - Sampler: `v2c_cbm/data/loader.py:80`

**End-to-End Usage**
- Build Tokenizer Artifacts
  - Use prebuilt JSONs (e.g., `concept_vocabulary/class2concepts-flower.json:1`) or generate via code appendix steps (0–3), then run:
    - `scripts/build_tokenizer.py:1`
- Train and Evaluate
  - Training: `scripts/train.py:1` (uses Hydra configs under `configs/`)
  - Evaluation: `scripts/evaluate.py:1`

**Notes on Design Choices**
- The tokenizer pipeline explicitly implements the paper’s missing details: common-word vocabulary (atomic/bigram/trigram), class-wise U^q construction using a VLM (CLIP), and codebook filtering driven by image–text similarities over U^q.
- The in-repo tokenizer module (`v2c_cbm/tokenizer/`) also provides heuristic filters and quantizers that can be optionally layered on top of the code-appendix-derived class2concepts to further refine concept sets or discretize concept probabilities during training.

