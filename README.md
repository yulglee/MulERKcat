<h1 align="center">MulERKcat</h1>

<p align="center"><strong>Enzyme turnover number (<i>k</i><sub>cat</sub>) prediction from protein sequences and chemical reactions</strong></p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#framework">Framework</a> ·
  <a href="#repository-structure">Repository Structure</a> ·
  <a href="#getting-started">Getting Started</a> ·
  <a href="#training">Training</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#downstream-ecgem-validation">Downstream Validation</a>
</p>

---

## Overview

**MulERKcat** is a multimodal deep learning framework that integrates enzyme amino acid sequences, reaction SMILES, molecular graphs, and molecular fingerprints to predict enzyme turnover numbers ($k_{\mathrm{cat}}$). It combines pretrained protein and chemical reaction encoders with hierarchical graph neural networks and multi-head cross-attention modules.

The regression target is $\log_{10}(k_{\mathrm{cat}})$. All model predictions and evaluation metrics are computed in this base-10 logarithmic scale:

- **Protein sequence representation:** ESM-2 (`esm2_t33_650M_UR50D`) embeddings projected to 256 dimensions (`1280 → 256`).
- **Enzymatic reaction representation:** RXNFP (`RXNBERTFingerprintGenerator`) embeddings derived from reaction SMILES (`substrates>>products`).
- **Molecular graph representation:** 3-layer Graph Isomorphism Networks (`GNN_graphpred`, `graph_pooling='mean'`) for individual substrate and product graphs.
- **Molecular set-level representation:** Higher-order Multi-head Graph Attention Networks (`High_order_MGAT`) over block-diagonal molecular graphs augmented with a 1024-bit Morgan fingerprint super-node.
- **Multimodal feature fusion:** Bidirectional multi-head cross-attention (`heads=4`) across paired modalities followed by feature concatenation and an MLP regression head.

---

## Framework

<p align="center">
  <a href="assets/Fig0A_MulERkcat_framework.pdf">
    <img src="assets/MulERKcat_framework.png" alt="MulERKcat framework: preprocessing, enzyme sequence and enzymatic reaction encoders, molecular GIN and set-level GAT branches, multi-head cross-attention, feature aggregation, and turnover number prediction." width="960">
  </a>
</p>

**Figure 1. MulERKcat architecture.** Reaction records are converted into molecular graphs, fingerprints, reaction SMILES, and protein sequence representations. Modality-specific features are refined via cross-attention and fused by a regression head to predict $\log_{10}(k_{\mathrm{cat}})$. Click the figure to open the vector PDF.

> **Implementation note:** In `Kcat_pre_model.py`, the GIN branches use `graph_pooling='mean'`, the protein and reaction branches apply max pooling over sequence tokens after cross-attention, and the GAT branches extract the super-node embedding (`[-1, :]`).

---

## Repository Structure

```text
MulERKcat/
├── README.md
├── requirements.txt                 # Python package inventory
├── project_paths.py                 # Centralized paths and environment variable overrides
├── check_inputs.py                  # Pre-flight verification for data and checkpoints
├── train.py                         # Model training and per-epoch test evaluation
├── Kcat_pre_model.py                # Multimodal MulERKcat network definition
├── GIN_two_output.py                # Molecular Graph Isomorphism Network (GIN) encoder
├── GNN_pre.py                       # Higher-order Multi-head Graph Attention (MGAT) module
├── get_reaction_str.py              # Reaction SMILES formatting (precursors>>products)
├── boss.py                          # RXNFP / BERT reaction fingerprint utilities
├── to.py                            # Regex SMILES tokenizer and canonicalization
├── co.py                            # Abstract fingerprint generator interfaces
├── data_class.py                    # Molecule and reaction sample data structures
├── load_data.py                     # Pickle dataset loader and sample wrappers
├── test_data_by_load_parameter.py   # Standalone inference and evaluation script
├── load_parameter.py                # Evaluation metrics and per-sample CSV export
├── test_program.py                  # In-training evaluation helper
├── checkpoints/                     # Pretrained and fine-tuned weights (download via Zenodo)
├── Dataset/                         # Processed benchmark dataset (download via Zenodo)
├── assets/                          # Architecture figures (PNG and PDF)
├── Growth_simulation/               # Downstream FBA growth-rate simulation across 25 yeast species
└── Proteome_prediction/             # Downstream proteome allocation benchmark across 4 yeast species
