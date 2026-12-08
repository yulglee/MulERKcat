<h1 align="center">MulERKcat</h1>

<p align="center"><strong>Enzyme turnover number prediction from protein sequences and chemical reactions</strong></p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#framework">Framework</a> ·
  <a href="#getting-started">Getting started</a> ·
  <a href="#training">Training</a> ·
  <a href="#evaluation">Evaluation</a> ·
</p>

## Overview

**MulERKcat** integrates enzyme sequences, reaction SMILES, molecular graphs, and molecular fingerprints to predict enzyme turnover numbers ($k_{\mathrm{cat}}$). It combines pretrained protein and reaction encoders with graph neural networks and cross-attention modules.

The regression target is $\log_{10}(k_{\mathrm{cat}})$. Model predictions and regression metrics use this logarithmic scale.

- **Protein information:** ESM-2-ABS representations of enzyme amino acid sequences.
- **Reaction information:** RXNFP-EC representations of reaction SMILES.
- **Molecular information:** GINs representations of substrate and product molecular graphs.
- **Set-level information:** GATs representations with substrate and product molecular set graphs.
- **Feature fusion:** cross-attention, feature concatenation, and a regression head.

## Framework

<p align="center">
  <a href="assets/Fig0A_MulERkcat_framework.pdf">
    <img src="assets/MulERKcat_framework.png" alt="MulERKcat framework: preprocessing, enzyme sequence and enzymatic reaction encoders, molecular GIN and set-level GAT branches, multi-head cross-attention, feature aggregation, and turnover number prediction." width="960">
  </a>
</p>

**Figure 1. MulERKcat framework.** Reaction records are converted into molecular representations. enzyme sequence, enzymatic reaction, molecular, and molecular set-level features are combined through cross-attention and a regression head. Click the figure to open the original PDF.

**Implementation note:** the GIN branches use `graph_pooling='mean'` in `Kcat_pre_model.py`. Protein and reaction representations use max pooling; GAT branches select the super-node representation. Refer to the executable code for the implemented pooling behavior.

## Repository structure

```text
MulERKcat/
├── README.md
├── requirements.txt                 # Dependency inventory, not a version lockfile
├── project_paths.py                 # Portable paths and environment overrides
├── train.py                         # Training entry point
├── Kcat_pre_model.py                 # Multimodal prediction model
├── GIN_two_output.py                 # Molecular GIN encoder
├── GNN_pre.py                       # Graph attention modules
├── get_reaction_str.py               # Reaction SMILES construction
├── boss.py                          # RXNFP/BERT representation utilities
├── to.py                            # SMILES tokenization
├── co.py                            # Fingerprint interfaces
├── data_class.py                    # Sample and molecule data structures
├── load_data.py                     # Dataset loading
├── test_data_by_load_parameter.py   # Evaluation with an existing checkpoint
├── load_parameter.py                # Evaluation metrics and predictions
├── test_program.py                  # Additional evaluation utilities
├── checkpoints/                     # External model weights
├── assets/                          # Framework PNG and original PDF
```

## Getting started

### 1. Prepare the environment

Use the original working training environment when available. The source archive does not contain a version-pinned environment specification; a fresh-install configuration has not been validated.

The [dependency inventory](requirements.txt) lists the imported packages: PyTorch, PyTorch Geometric, torch-scatter, RDKit, fair-esm, Transformers, RXNFP, NumPy, pandas, SciPy, scikit-learn, tqdm, sentencepiece, and setuptools providing `pkg_resources`.

Retain compatible PyTorch/CUDA/PyG/torch-scatter builds and ESM/RXNFP/Transformers versions. The optional Minhash utility in `boss.py` additionally imports `tmap`; training does not use it.

### 2. Prepare benchmark data

The supplied archive includes in the benchmark dataset from zenodo.

Keep the processed dataset and atom vocabulary together. Preprocessing is unnecessary when using the supplied processed data.

### 3. Provide pretrained checkpoints
The parameters of relative models are provided in zenodo.

| Default location | Required for | Expected dictionary key(s) |
| --- | --- | --- |
| `checkpoints/model_info.pkl` | Training and evaluation | `model_state_dict` |
| `checkpoints/rxnfp_checkpoint.pth` | Training and evaluation | `rxnfp_state_dict` |
| `checkpoints/K_cat_parameter.pth` | Evaluation only | `k_cat_predict`, `k_cat_predict_rxnfp_generator.model` |


### 4. Check inputs

From the repository root, run:

```bash
python check_inputs.py --mode train
```

### Optional: configure paths

| Environment variable | Default |
| --- | --- |
| `MULERKCAT_DATA_DIR` | `Dataset/Benchmark_dataset` |
| `MULERKCAT_CHECKPOINT_DIR` | `checkpoints` |
| `MULERKCAT_OUTPUT_DIR` | `results` |
| `MULERKCAT_ATOM_DICT` | `<data directory>/atom_dict.pkl` |
| `MULERKCAT_DATASET` | `<data directory>/Dataset.pkl` |
| `MULERKCAT_ESM_CHECKPOINT` | `<checkpoint directory>/model_info.pkl` |
| `MULERKCAT_RXNFP_CHECKPOINT` | `<checkpoint directory>/rxnfp_checkpoint.pth` |
| `MULERKCAT_MODEL_CHECKPOINT` | `<checkpoint directory>/K_cat_parameter.pth` |
## Training

After preparing dependencies, data, and initialization checkpoints:

```bash
python train.py
```

The script uses the first 3,421 samples (`dataset[:3421]`), shuffles the training subset each epoch, and updates the model one sample at a time.

| Setting | Value in the supplied script |
| --- | --- |
| Random seed | `3407` |
| Epochs | `50` |
| Target | `log10(kcat)` |
| Loss | Mean squared error |
| Optimizer | Adam |
| ESM-2 learning rate | `4e-6` |
| RXNFP/BERT learning rate | `4e-7` |
| Graph and interaction module learning rate | `4e-6` |
| Protein projection | `1280 → 256`; parameters remain frozen |
| Protein sequence truncation | First `1000` residues |

Training prints epoch, cumulative elapsed time, training RMSE, training R², and training Pearson correlation. After training it writes:

```text
results/metrics_results.csv
```

CSV columns are `RMSE_train`, `R2_train`, and `PCC_train`, with one row per epoch. These metrics use predictions collected during that epoch updates, rather than a separate evaluation of the final epoch model.

## Evaluation

Evaluate an existing full-model checkpoint with:

```bash
python check_inputs.py --mode evaluate
python test_data_by_load_parameter.py
```

Model construction still requires both initialization checkpoints before the full-model checkpoint is loaded.

**The supplied entry point evaluates `dataset_train`, the first 3,421 samples. These are training-set results, not held-out test-set results.**

Predictions are written to:

```text
results/MulERKCat_train_sample_results.csv
```

| Column | Meaning |
| --- | --- |
| `kcat_values` | Original sample target |
| `correct_values(log10)` | Base-10 logarithm of the target |
| `predicted_values(log10)` | Model prediction in log space |

Evaluation calculates MAE, RMSE, R², and Pearson correlation in log space. Transform a prediction $\hat{y}$ back to the original scale as $10^{\hat{y}}$.

## Data preprocessing

The script extracts `substrates`, `products`, `Sequence`, and `kcat_values`, converts InChI identifiers to SMILES, and creates atom indices, adjacency matrices, bond attributes, and 1024-bit Morgan fingerprints with radius 2. Multiple target values within a sample are reduced by their arithmetic mean.

```bash
python check_inputs.py --mode preprocess
python Dataset/Benchmark_dataset/Data_process.py
```

Preprocessing will overwrites `atom_dict.pkl` and `Dataset.pkl`. Use the supplied processed files unless regeneration is intended.

## Acknowledgements

This implementation uses [ESM](https://github.com/facebookresearch/esm), [RXNFP](https://github.com/rxn4chemistry/rxnfp), [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric), and [RDKit](https://github.com/rdkit/rdkit). Consult the upstream projects for their references and license terms.
