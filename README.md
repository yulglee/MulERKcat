# MulERKcat

**Enzyme turnover number ($k_{\mathrm{cat}}$) prediction from protein sequences and chemical reactions**

[Overview](#overview) · [Framework](#framework) · [Repository Structure](#repository-structure) · [Getting Started](#getting-started) · [Training](#training) · [Evaluation](#evaluation) · [Downstream ecGEM Validation](#downstream-ecgem-validation) · [Data Preprocessing](#data-preprocessing)

---

## Overview

**MulERKcat** is a multimodal deep learning framework that integrates enzyme amino acid sequences, reaction SMILES, molecular graphs, and molecular fingerprints to predict enzyme turnover numbers ($k_{\mathrm{cat}}$). It combines pretrained protein and chemical reaction encoders with hierarchical graph neural networks and multi-head cross-attention modules.

The regression target is $\log_{10}(k_{\mathrm{cat}})$. All model predictions and evaluation metrics are computed in this base-10 logarithmic scale:

- **Protein sequence representation:** ESM-2 (`esm2_t33_650M_UR50D`) embeddings projected to 256 dimensions (`1280 -> 256`).
- **Enzymatic reaction representation:** RXNFP (`RXNBERTFingerprintGenerator`) embeddings derived from reaction SMILES (`substrates>>products`).
- **Molecular graph representation:** 3-layer Graph Isomorphism Networks (`GNN_graphpred`, `graph_pooling='mean'`) for individual substrate and product graphs.
- **Molecular set-level representation:** Higher-order Multi-head Graph Attention Networks (`High_order_MGAT`) over block-diagonal molecular graphs augmented with a 1024-bit Morgan fingerprint super-node.
- **Multimodal feature fusion:** Bidirectional multi-head cross-attention (`heads=4`) across paired modalities, followed by feature concatenation and an MLP regression head.

---

## Framework

[![MulERKcat framework: preprocessing, enzyme sequence and enzymatic reaction encoders, molecular GIN and set-level GAT branches, multi-head cross-attention, feature aggregation, and turnover number prediction.](assets/MulERKcat_framework.png)](assets/Fig0A_MulERkcat_framework.pdf)

**Figure 1. MulERKcat architecture.** Reaction records are converted into molecular graphs, fingerprints, reaction SMILES, and protein sequence representations. Modality-specific features are refined via cross-attention and fused by a regression head to predict $\log_{10}(k_{\mathrm{cat}})$. Click the figure to open the original PDF (`assets/Fig0A_MulERkcat_framework.pdf`).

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
├── Growth_simulation/               # Downstream FBA growth-rate simulation (25 yeast species)
└── Proteome_prediction/             # Downstream proteome allocation benchmark (4 yeast species)
```

---

## Getting Started

### 1. Prepare the Environment

Install the dependencies listed in [`requirements.txt`](requirements.txt) in an environment with compatible **PyTorch**, **CUDA**, **PyTorch Geometric (`torch_geometric`)**, and **`torch-scatter`** builds:

- **Deep learning & cheminformatics:** `torch`, `torch_geometric`, `torch_scatter`, `fair-esm`, `transformers`, `rxnfp`, `rdkit`, `sentencepiece`
- **Scientific computing & utilities:** `numpy`, `pandas`, `scipy`, `scikit-learn`, `tqdm`, `setuptools` (providing `pkg_resources`)

> **Note:** `RXNBERTMinhashFingerprintGenerator` in `boss.py` optionally imports `tmap`, which is not used during training or standard evaluation.

### 2. Download External Data and Checkpoints (Zenodo)

Benchmark datasets and model checkpoints are hosted on Zenodo. Download the archives from the links below and place them in their default directories:

- **Zenodo Repository / DOI:** `[Insert Zenodo Link Here]`

| Resource Category | File(s) | Default Local Path | Zenodo Link |
| :--- | :--- | :--- | :--- |
| **Benchmark Dataset** | `Dataset.pkl`, `atom_dict.pkl` | `Dataset/Benchmark_dataset/` | `[Insert Zenodo Link Here]` |
| **Protein Encoder Weights** | `model_info.pkl` | `checkpoints/model_info.pkl` | `[Insert Zenodo Link Here]` |
| **Reaction Encoder Weights** | `rxnfp_checkpoint.pth` | `checkpoints/rxnfp_checkpoint.pth` | `[Insert Zenodo Link Here]` |
| **Trained MulERKcat Weights** *(Evaluation)* | `K_cat_parameter.pth` | `checkpoints/K_cat_parameter.pth` | `[Insert Zenodo Link Here]` |

#### Expected Checkpoint Dictionary Keys

| Checkpoint File | Required For | Expected Keys |
| :--- | :--- | :--- |
| `checkpoints/model_info.pkl` | Training and evaluation | `model_state_dict` |
| `checkpoints/rxnfp_checkpoint.pth` | Training and evaluation | `rxnfp_state_dict` |
| `checkpoints/K_cat_parameter.pth` | Evaluation only | `k_cat_predict`, `k_cat_predict_rxnfp_generator.model` |

### 3. Verify Inputs

From the repository root, run:

```bash
python check_inputs.py --mode train
```

### Optional: Configure Custom Paths

Default file paths can be overridden via environment variables (defined in `project_paths.py`):

| Environment Variable | Default Path |
| :--- | :--- |
| `MULERKCAT_DATA_DIR` | `Dataset/Benchmark_dataset` |
| `MULERKCAT_CHECKPOINT_DIR` | `checkpoints` |
| `MULERKCAT_OUTPUT_DIR` | `results` |
| `MULERKCAT_ATOM_DICT` | `<MULERKCAT_DATA_DIR>/atom_dict.pkl` |
| `MULERKCAT_DATASET` | `<MULERKCAT_DATA_DIR>/Dataset.pkl` |
| `MULERKCAT_ESM_CHECKPOINT` | `<MULERKCAT_CHECKPOINT_DIR>/model_info.pkl` |
| `MULERKCAT_RXNFP_CHECKPOINT` | `<MULERKCAT_CHECKPOINT_DIR>/rxnfp_checkpoint.pth` |
| `MULERKCAT_MODEL_CHECKPOINT` | `<MULERKCAT_CHECKPOINT_DIR>/K_cat_parameter.pth` |

---

## Training

After preparing the environment, benchmark dataset, and initialization checkpoints (`model_info.pkl` and `rxnfp_checkpoint.pth`), run:

```bash
python train.py
```

`train.py` uses the first **3,421** records (`dataset[:3421]`) as the training set (`dataset_train`) and the remaining records (`dataset[3421:]`) as the held-out test set (`dataset_test`).

### Training Configuration

| Setting | Value |
| :--- | :--- |
| Random seed | `3407` |
| Epochs | `50` |
| Batch size | `1` (sample-wise updates, shuffled each epoch) |
| Regression target | $\log_{10}(k_{\mathrm{cat}})$ |
| Loss function | Mean Squared Error (`nn.MSELoss`) |
| Optimizer | Adam |
| ESM-2 learning rate | `4e-6` |
| RXNFP / BERT learning rate | `4e-7` |
| Graph and cross-attention learning rate | `4e-6` |
| Protein projection layer | `Linear(1280, 256)` (frozen; `requires_grad=False`) |
| Protein sequence truncation | First `1000` amino acid residues |

### Training Outputs

At each epoch, `train.py` logs `Epoch`, `Time(sec)`, `RMSE_train`, `R2_train`, `MAE_test`, `RMSE_test`, `R2_test`, and `Pearson_test`. Whenever `Pearson_test` improves, the best weights are saved to `checkpoints/K_cat_parameter.pth`.

After training finishes, per-epoch metrics are written to `results/metrics_results.csv` with the following columns:

- `RMSE_train`, `R2_train`, `PCC_train`
- `RMSE_test`, `R2_test`, `PCC_test`

---

## Evaluation

Evaluate an existing trained checkpoint (`K_cat_parameter.pth`) with:

```bash
python check_inputs.py --mode evaluate
python test_data_by_load_parameter.py
```

> **Note:** Model construction still requires both initialization checkpoints (`model_info.pkl` and `rxnfp_checkpoint.pth`) before loading `K_cat_parameter.pth`. By default, `test_data_by_load_parameter.py` evaluates `dataset_train`; set `dataset=dataset_test` in `test.test(...)` to evaluate the held-out test split.

Predictions are written to `results/MulERKCat_train_sample_results.csv`:

| Column | Description |
| :--- | :--- |
| `kcat_values` | Ground-truth $k_{\mathrm{cat}}$ value in linear scale ($\mathrm{s}^{-1}$) |
| `correct_values(log10)` | Ground-truth $\log_{10}(k_{\mathrm{cat}})$ |
| `predicted_values(log10)` | Predicted $\log_{10}(k_{\mathrm{cat}})$ (convert back to linear scale via $10^{\hat{y}}$) |

---

## Downstream ecGEM Validation

This repository includes two downstream enzyme-constrained genome-scale metabolic model (ecGEM) validation pipelines:

1. **Growth Rate Simulation (`Growth_simulation/`):** Python/COBRApy FBA pipeline benchmarking growth rates across 25 yeast species and 155 batch cultivation conditions (`MulERKcat-ecGEMs` vs. `DLKcat-ecGEMs`). See [`Growth_simulation/README.md`](Growth_simulation/README.md).
2. **Proteome Allocation Prediction (`Proteome_prediction/`):** MATLAB pipeline constructing DL-ecGEMs and benchmarking proteome abundance predictions across 4 yeast species and 22 experimental conditions. See [`Proteome_prediction/README.md`](Proteome_prediction/README.md).

---

## Data Preprocessing

Keep the supplied `Dataset.pkl` and `atom_dict.pkl` files together; preprocessing is unnecessary when using the pre-processed Zenodo dataset.

To regenerate `atom_dict.pkl` and `Dataset.pkl` from raw reaction records (extracting `substrates`, `products`, `Sequence`, and `kcat_values`, converting InChI identifiers to SMILES, building molecular graphs, and computing 1024-bit Morgan fingerprints with radius 2):

```bash
python check_inputs.py --mode preprocess
python Dataset/Benchmark_dataset/Data_process.py
```

> **Warning:** Running `Data_process.py` overwrites existing `atom_dict.pkl` and `Dataset.pkl` files.

---

## Acknowledgements

This codebase builds upon [ESM](https://github.com/facebookresearch/esm), [RXNFP](https://github.com/rxn4chemistry/rxnfp), [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric), and [RDKit](https://www.rdkit.org/). Consult the upstream repositories for citation and licensing terms.
