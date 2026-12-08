"""Portable paths. Relative environment overrides resolve against this project."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def configured_path(variable, default):
    value = os.environ.get(variable)
    path = Path(value).expanduser() if value else Path(default)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


DATA_DIR = configured_path('MULERKCAT_DATA_DIR', 'Dataset/Benchmark_dataset')
CHECKPOINT_DIR = configured_path('MULERKCAT_CHECKPOINT_DIR', 'checkpoints')
OUTPUT_DIR = configured_path('MULERKCAT_OUTPUT_DIR', 'results')

ATOM_DICT_PATH = configured_path('MULERKCAT_ATOM_DICT', DATA_DIR / 'atom_dict.pkl')
DATASET_PATH = configured_path('MULERKCAT_DATASET', DATA_DIR / 'Dataset.pkl')
RAW_TRAIN_PATH = configured_path('MULERKCAT_RAW_TRAIN', DATA_DIR / 'train_df_kcat.pkl')
RAW_TEST_PATH = configured_path('MULERKCAT_RAW_TEST', DATA_DIR / 'test_df_kcat.pkl')
ESM_CHECKPOINT_PATH = configured_path('MULERKCAT_ESM_CHECKPOINT', CHECKPOINT_DIR / 'model_info.pkl')
RXNFP_CHECKPOINT_PATH = configured_path('MULERKCAT_RXNFP_CHECKPOINT', CHECKPOINT_DIR / 'rxnfp_checkpoint.pth')
MODEL_CHECKPOINT_PATH = configured_path('MULERKCAT_MODEL_CHECKPOINT', CHECKPOINT_DIR / 'K_cat_parameter.pth')
METRICS_PATH = OUTPUT_DIR / 'metrics_results.csv'
PREDICTIONS_PATH = OUTPUT_DIR / 'MulERKCat_train_sample_results.csv'

PREPROCESS_DIR = DATA_DIR / 'Raw_data' / '1'
SEQUENCE_MODEL_PATH = configured_path('MULERKCAT_SEQUENCE_MODEL', DATA_DIR / 'split_pro_sequence' / 'm.model')
