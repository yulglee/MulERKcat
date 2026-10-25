<h1 align="center">MulERKcat</h1>

<p align="center"><strong>Enzyme turnover number prediction from protein sequences and chemical reactions</strong></p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#framework">Framework</a> ·
  <a href="#getting-started">Getting started</a> ·
  <a href="#training">Training</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="docs/USAGE.zh-CN.md">中文说明</a>
</p>

## Overview

**MulERKcat** integrates enzyme sequences, reaction SMILES, molecular graphs, and molecular fingerprints to predict enzyme turnover numbers ($k_{\mathrm{cat}}$). It combines pretrained protein and reaction encoders with graph neural networks and cross-attention modules.

The regression target is $\log_{10}(k_{\mathrm{cat}})$. Model predictions and regression metrics use this logarithmic scale.

- **Protein information:** ESM-2 representations of enzyme amino acid sequences.
- **Reaction information:** RXNFP/BERT representations of reaction SMILES.
- **Molecular information:** GIN representations of substrate and product molecular graphs.
- **Set-level information:** GAT representations with fingerprint-derived super nodes.
- **Feature fusion:** cross-attention, feature concatenation, and a regression head.

> **Distribution status:** the supplied project archive contains the source scripts and benchmark data. The two task-specific initialization checkpoints required for training are not included. The training entry point records training metrics without evaluating the test set or saving model checkpoints.

## Framework

<p align="center">
  <a href="assets/Fig0A_MulERkcat_framework.pdf">
    <img src="assets/MulERKcat_framework.png" alt="MulERKcat framework: preprocessing, protein and reaction encoders, molecular GIN and set-level GAT branches, cross-attention, feature aggregation, and turnover number prediction." width="960">
  </a>
</p>

**Figure 1. MulERKcat framework.** Reaction records are converted into molecular representations. Protein, reaction, molecular, and set-level features are combined through cross-attention and a regression head. Click the figure to open the original PDF.

The schematic labels the pretrained encoders **ESM-2-ABS** and **RXNFP-EC**. The supplied scripts load their external checkpoints; they do not implement those upstream supervised pretraining procedures.

**Implementation note:** the GIN branches use `graph_pooling='mean'` in `Kcat_pre_model.py`, while the schematic labels their aggregation as Max Pooling. Protein and reaction representations use max pooling; GAT branches select the super-node representation. Refer to the executable code for the implemented pooling behavior.

## Repository structure

```text
MulERKcat/
├── README.md
├── requirements.txt                 # Dependency inventory, not a version lockfile
├── project_paths.py                 # Portable paths and environment overrides
├── check_inputs.py                  # File and module presence checks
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
├── Dataset/
│   ├── Benchmark_dataset/            # Data, preprocessing, and local data classes
│   ├── TurNuP_seq_ident/             # Supplied sequence-related files
│   └── TurNuP_smiles_ident/          # Supplied molecular similarity array
├── checkpoints/                     # External model weights
├── assets/                          # Framework PNG and original PDF
├── docs/USAGE.zh-CN.md               # Detailed Chinese usage notes
├── CHANGELOG.md
└── VERIFICATION.md
```

The `results/` directory is created when results are written.

## Getting started

### 1. Prepare the environment

Use the original working training environment when available. The source archive does not contain a version-pinned environment specification; a fresh-install configuration has not been validated.

The [dependency inventory](requirements.txt) lists the imported packages: PyTorch, PyTorch Geometric, torch-scatter, RDKit, fair-esm, Transformers, RXNFP, NumPy, pandas, SciPy, scikit-learn, tqdm, sentencepiece, and setuptools providing `pkg_resources`.

Retain compatible PyTorch/CUDA/PyG/torch-scatter builds and ESM/RXNFP/Transformers versions. The optional Minhash utility in `boss.py` additionally imports `tmap`; training does not use it.

### 2. Prepare benchmark data

The supplied archive includes the following files in `Dataset/Benchmark_dataset/`:

| File | Purpose |
| --- | --- |
| `Dataset.pkl` | Processed enzyme/reaction sample objects |
| `atom_dict.pkl` | Atom vocabulary paired with the processed dataset |
| `train_df_kcat.pkl`, `test_df_kcat.pkl` | Original benchmark DataFrames |
| `Raw_data_InChI.csv` | Extracted records with InChI identifiers |
| `Raw_data_Smiles.csv` | Records represented as SMILES |

Keep the processed dataset and atom vocabulary together. Preprocessing is unnecessary when using the supplied processed data. The training script does not read the two `TurNuP_*_ident/` directories.

**GitHub hosting:** `Dataset.pkl` is approximately 436 MiB. Use Git LFS, release assets, or external storage to distribute it. GitHub browser uploads are limited to 25 MiB per file, and ordinary Git pushes reject files larger than 100 MiB. See [GitHub's large-file documentation](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github). A public dataset download URL has not been provided in this distribution.

### 3. Provide pretrained checkpoints

| Default location | Required for | Expected dictionary key(s) |
| --- | --- | --- |
| `checkpoints/model_info.pkl` | Training and evaluation | `model_state_dict` |
| `checkpoints/rxnfp_checkpoint.pth` | Training and evaluation | `rxnfp_state_dict` |
| `checkpoints/K_cat_parameter.pth` | Evaluation only | `k_cat_predict`, `k_cat_predict_rxnfp_generator.model` |

These files were not included in the original archive. See [checkpoint notes](checkpoints/README.md). Model construction also uses the original ESM-2 pretrained-model loader and BERT/tokenizer resources distributed with RXNFP.

### 4. Check inputs

From the repository root, run:

```bash
python check_inputs.py --mode train
```

This checks file and module presence without loading weights or starting training. Missing inputs return exit code `1`. A successful check does not validate package versions, checkpoint contents, or CUDA execution.

### Optional: configure paths

Default paths resolve against the repository root. Environment overrides may be absolute or relative; relative overrides also resolve against the repository root.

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

Linux shell example:

```bash
export MULERKCAT_ESM_CHECKPOINT=/srv/models/model_info.pkl
export MULERKCAT_RXNFP_CHECKPOINT=/srv/models/rxnfp_checkpoint.pth
python check_inputs.py --mode train
python train.py
```

PowerShell example:

```powershell
$env:MULERKCAT_ESM_CHECKPOINT = "E:/shared_models/model_info.pkl"
$env:MULERKCAT_RXNFP_CHECKPOINT = "E:/shared_models/rxnfp_checkpoint.pth"
python check_inputs.py --mode train
python train.py
```

Replace example locations with the actual checkpoint paths. Additional preprocessing overrides are documented in [the Chinese usage guide](docs/USAGE.zh-CN.md).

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

CSV columns are `RMSE_train`, `R2_train`, and `PCC_train`, with one row per epoch. These metrics use predictions collected during that epoch's updates, rather than a separate evaluation of the final epoch model.

**`train.py` does not evaluate the test set or save model weights.** It does not produce `K_cat_parameter.pth`. Existing metrics at the same location are overwritten; use a different `MULERKCAT_OUTPUT_DIR` for separate runs.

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

**Check the CSV source before regenerating data.** The original workflow writes converted CSV files to `Dataset/Benchmark_dataset/Raw_data/1/`, but constructs samples from the existing `Dataset/Benchmark_dataset/Raw_data_Smiles.csv`. This behavior is preserved: newly converted records are not automatically selected for sample construction.

Preprocessing overwrites `atom_dict.pkl` and `Dataset.pkl`. Use the supplied processed files unless regeneration is intended. See [detailed usage notes](docs/USAGE.zh-CN.md) for additional original-code limitations.

## Reproducibility and validation

- Model names, serialized data types, checkpoint keys, and training computations are retained. Chinese Python comments have been translated into English.
- Static checks cover compilation, training-core comparison, path resolution, and SHA-256 comparison of all 857 original non-Python data files.
- Full training and evaluation were not executed during source preparation because external checkpoints and parts of the ML environment were unavailable.
- Dependency versions, checkpoint compatibility, and numerical reproducibility remain to be validated in the original environment. Removing test forward passes can change subsequent random-number consumption.

See [verification details](VERIFICATION.md) and [preparation changes](CHANGELOG.md).

## Acknowledgements

This implementation uses [ESM](https://github.com/facebookresearch/esm), [RXNFP](https://github.com/rxn4chemistry/rxnfp), [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric), and [RDKit](https://github.com/rdkit/rdkit). Consult the upstream projects for their references and license terms.
