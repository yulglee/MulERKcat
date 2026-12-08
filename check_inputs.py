"""Check required file presence without importing ML packages or loading pickle."""

import argparse
from importlib.util import find_spec

import project_paths as paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['train', 'evaluate', 'preprocess'], default='train')
    args = parser.parse_args()
    required = {
        'train': ['ATOM_DICT_PATH', 'DATASET_PATH', 'ESM_CHECKPOINT_PATH', 'RXNFP_CHECKPOINT_PATH'],
        'evaluate': ['ATOM_DICT_PATH', 'DATASET_PATH', 'ESM_CHECKPOINT_PATH',
                     'RXNFP_CHECKPOINT_PATH', 'MODEL_CHECKPOINT_PATH'],
        'preprocess': ['RAW_TRAIN_PATH', 'RAW_TEST_PATH'],
    }[args.mode]
    if args.mode == 'preprocess':
        files = [(name, getattr(paths, name)) for name in required]
        files.append(('SMILES_CSV', paths.DATA_DIR / 'Raw_data_Smiles.csv'))
        modules = ['pandas', 'torch', 'rdkit', 'numpy', 'sentencepiece']
    else:
        files = [(name, getattr(paths, name)) for name in required]
        modules = ['numpy', 'pandas', 'torch', 'torch_geometric', 'torch_scatter',
                   'rdkit', 'scipy', 'sklearn', 'tqdm', 'esm', 'transformers',
                   'rxnfp', 'pkg_resources']
    missing = False
    for name, path in files:
        present = path.is_file()
        missing |= not present
        print(f"{'OK' if present else 'MISSING'} file {name}: {path}")
    for module in modules:
        present = find_spec(module) is not None
        missing |= not present
        print(f"{'FOUND' if present else 'MISSING'} module {module}")
    print('Presence checks only: versions, checkpoint contents, CUDA and model execution are not verified.')
    return 1 if missing else 0


if __name__ == '__main__':
    raise SystemExit(main())
