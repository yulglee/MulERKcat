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

**Figure 1. MulERKcat architecture.** Reaction records are converted into molecular graphs, fingerprints, reaction SMILES, and protein sequence representations. Modality-specific features are refined via cross-attention and fused by a regression head to predict $\log_{10}(k_{\mathrm{cat}})$. Click the figure to open the vector PDF (`assets/Fig0A_MulERkcat_framework.pdf`).

> **Implementation note:** In `Kcat_pre_model.py`, the GIN branches use `graph_pooling='mean'`, the protein and reaction branches apply max pooling over sequence tokens after cross-attention, and the GAT branches extract the super-node embedding (`[-1, :]`).

---

## Repository Structure

```text
MulERKcat/
├── README.md
├── requirements.txt                 # Python dependency inventory
├── project_paths.py                 # Centralized paths and environment variable overrides
├── check_inputs.py                  # Pre-flight verification for datasets and checkpoints
├── train.py                         # Model training and per-epoch evaluation entry point
├── Kcat_pre_model.py                # Multimodal MulERKcat architecture
├── GIN_two_output.py                # Molecular Graph Isomorphism Network (GIN) encoder
├── GNN_pre.py                       # Higher-order Multi-head Graph Attention (MGAT) module
├── get_reaction_str.py              # Reaction SMILES construction (substrates>>products)
├── boss.py                          # RXNFP / BERT reaction representation utilities
├── to.py                            # Regex SMILES tokenizer and canonicalization
├── co.py                            # Abstract fingerprint generator interfaces
├── data_class.py                    # Sample and molecule data structures
├── load_data.py                     # Pickle dataset loader
├── test_data_by_load_parameter.py   # Standalone checkpoint evaluation script
├── load_parameter.py                # Evaluation metrics and CSV export
├── test_program.py                  # In-training evaluation helper
├── assets/                          # Architecture PNG and vector PDF
├── Growth_simulation/               # Downstream FBA growth-rate simulation (25 yeast species)
├── Proteome_prediction/             # Downstream proteome allocation prediction (4 yeast species)
├── Dataset/                         # Local directory for Zenodo benchmark datasets (create locally)
└── checkpoints/                     # Local directory for Zenodo model weights (create locally)
```

---

## Getting Started

### 1. Prepare the Environment

Install the packages listed in [`requirements.txt`](requirements.txt) in an environment with compatible **PyTorch**, **CUDA**, **PyTorch Geometric (`torch_geometric`)**, and **`torch-scatter`** builds:

- **Deep learning & cheminformatics:** `torch`, `torch_geometric`, `torch_scatter`, `fair-esm`, `transformers`, `rxnfp`, `rdkit`, `sentencepiece`
- **Scientific computing & utilities:** `numpy`, `pandas`, `scipy`, `scikit-learn`, `tqdm`, `setuptools` (providing `pkg_resources`)

> **Note:** `RXNBERTMinhashFingerprintGenerator` in `boss.py` optionally imports `tmap`, which is not required for training or standard evaluation.

### 2. Download External Data and Checkpoints from Zenodo

All large datasets, pretrained encoder weights, trained MulERKcat checkpoints, and yeast proteome FASTA files (11 files, 8.48 GB total) are hosted on Zenodo:

- **Zenodo Access Link (Review Preview):** [Open Zenodo Record #23640990](https://zenodo.org/records/23640990?preview=1&token=eyJhbGciOiJIUzUxMiJ9.eyJpZCI6IjFlNjA5ZjhhLTVhNjYtNDhhYi04YjNiLTJlMGZmY2I4YWFiOCIsImRhdGEiOnt9LCJyYW5kb20iOiJiMThkMDU4ZDA0MzBmODE2MDhjZDRlNTA0OTMxNzYyYiJ9.p6_Td6mmWXZDt56RP4FjeLw-rqqot9JTuGq8_TWzjjJto6WugxylpxWVcea6A6DhQieoXQ3uy6zjH5FpR8Xf1A)

Download the required files from the Zenodo page above and place them into the corresponding local paths:

#### Core Files for Training, Evaluation, and Downstream Pipelines

| File | Size | Purpose | Default Local Path |
| :--- | :--- | :--- | :--- |
| `Dataset.pkl` | 456.91 MB | Processed benchmark dataset (`data` objects) | `Dataset/Benchmark_dataset/Dataset.pkl` |
| `atom_dict.pkl` | 154 bytes | Atom vocabulary paired with `Dataset.pkl` | `Dataset/Benchmark_dataset/atom_dict.pkl` |
| `model_info.pkl` | 5.21 GB | Pretrained ESM-2 protein encoder weights (`model_state_dict`) | `checkpoints/model_info.pkl` |
| `rxnfp_checkpoint.pth` | 26.78 MB | Pretrained RXNFP reaction encoder weights (`rxnfp_state_dict`) | `checkpoints/rxnfp_checkpoint.pth` |
| `K_cat_parameter.pth` | 2.66 GB | Trained full MulERKcat checkpoint for evaluation | `checkpoints/K_cat_parameter.pth` |
| `Proteinfasta.zip` | 6.69 MB | Protein FASTA files for 4 yeast species (Proteome pipeline) | Extract to `Proteome_prediction/Proteinfasta/` |

#### Raw and Supplementary Datasets Included on Zenodo

| File | Size | Description |
| :--- | :--- | :--- |
| `Raw_data_Smiles.csv` | 2.68 MB | Raw enzymatic reaction dataset formatted with SMILES |
| `Raw_data_InChI.csv` | 3.94 MB | Raw enzymatic reaction dataset formatted with InChI identifiers |
| `train_df_kcat.pkl` | 81.85 MB | Pre-split training DataFrame for $k_{\mathrm{cat}}$ benchmarking |
| `test_df_kcat.pkl` | 23.64 MB | Pre-split test DataFrame for $k_{\mathrm{cat}}$ benchmarking |
| `EC-number dataset.csv` | 14.98 MB | Supplementary EC-number reaction dataset |

#### Expected Checkpoint Dictionary Keys

| Checkpoint File | Required For | Expected Keys |
| :--- | :--- | :--- |
| `checkpoints/model_info.pkl` | Training and evaluation | `model_state_dict` |
| `checkpoints/rxnfp_checkpoint.pth` | Training and evaluation | `rxnfp_state_dict` |
| `checkpoints/K_cat_parameter.pth` | Evaluation only | `k_cat_predict`, `k_cat_predict_rxnfp_generator.model` |

### 3. Verify Local Inputs

From the repository root, verify that all required datasets and checkpoints are properly placed:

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

After placing `Dataset.pkl`, `atom_dict.pkl`, `model_info.pkl`, and `rxnfp_checkpoint.pth` into their default locations, run:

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

At each epoch, `train.py` logs `Epoch`, `Time(sec)`, `RMSE_train`, `R2_train`, `MAE_test`, `RMSE_test`, `R2_test`, and `Pearson_test`. Whenever `Pearson_test` improves, the best model weights are saved to `checkpoints/K_cat_parameter.pth`.

After all 50 epochs finish, epoch-wise metrics are written to `results/metrics_results.csv` with the columns `RMSE_train`, `RMSE_test`, `R2_train`, `R2_test`, `PCC_train`, and `PCC_test`.

---

## Evaluation

Evaluate an existing trained checkpoint (`checkpoints/K_cat_parameter.pth`) with:

```bash
python check_inputs.py --mode evaluate
python test_data_by_load_parameter.py
```

> **Note:** Model construction still requires both initialization checkpoints (`model_info.pkl` and `rxnfp_checkpoint.pth`) before loading `K_cat_parameter.pth`. By default, `test_data_by_load_parameter.py` evaluates `dataset_train`; update the `dataset=` argument in `test.test(...)` to `dataset_test` to export held-out test-set predictions.

Predictions are written to `results/MulERKCat_train_sample_results.csv`:

| Column | Description |
| :--- | :--- |
| `kcat_values` | Ground-truth $k_{\mathrm{cat}}$ value in linear scale ($\mathrm{s}^{-1}$) |
| `correct_values(log10)` | Ground-truth $\log_{10}(k_{\mathrm{cat}})$ |
| `predicted_values(log10)` | Predicted $\log_{10}(k_{\mathrm{cat}})$ (convert back to linear scale via $10^{\hat{y}}$) |

Evaluation computes MAE, RMSE, $R^2$, and Pearson correlation in $\log_{10}$ space.

---

## Downstream ecGEM Validation

This repository includes two downstream enzyme-constrained genome-scale metabolic model (ecGEM) validation workflows:

1. **Growth Rate Simulation (`Growth_simulation/`):** Python/COBRApy FBA pipeline benchmarking growth rates across 25 yeast species and 155 batch cultivation conditions (`MulERKcat-ecGEMs` vs. `DLKcat-ecGEMs`). See [`Growth_simulation/`](Growth_simulation/) for details.
2. **Proteome Allocation Prediction (`Proteome_prediction/`):** MATLAB pipeline constructing DL-ecGEMs and benchmarking proteome abundance predictions across 4 yeast species (*Saccharomyces cerevisiae*, *Kluyveromyces lactis*, *Kluyveromyces marxianus*, and *Yarrowia lipolytica*) under 22 experimental conditions. Download `Proteinfasta.zip` from the Zenodo link above and extract it to `Proteome_prediction/Proteinfasta/` before running. See [`Proteome_prediction/`](Proteome_prediction/) for details.

---

## Data Preprocessing

Keep the supplied `Dataset.pkl` and `atom_dict.pkl` files together; preprocessing is unnecessary when using the pre-processed files from Zenodo.

To regenerate `atom_dict.pkl` and `Dataset.pkl` from raw reaction records (extracting `substrates`, `products`, `Sequence`, and `kcat_values`, converting InChI identifiers to SMILES, building molecular graphs, and computing 1024-bit Morgan fingerprints with radius 2):

```bash
python check_inputs.py --mode preprocess
python Dataset/Benchmark_dataset/Data_process.py
```

> **Warning:** Running `Data_process.py` overwrites existing `atom_dict.pkl` and `Dataset.pkl` files.

---

## Acknowledgements

This implementation builds upon [ESM](https://github.com/facebookresearch/esm), [RXNFP](https://github.com/rxn4chemistry/rxnfp), [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric), and [RDKit](https://www.rdkit.org/). Consult the upstream repositories for citation and licensing terms.
