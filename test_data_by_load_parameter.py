from project_paths import ATOM_DICT_PATH, DATASET_PATH, MODEL_CHECKPOINT_PATH, PREDICTIONS_PATH
import random
from load_parameter import Tester
import os
from load_data import *
from Kcat_pre_model import *


_original_torch_load = torch.load

# Define a torch.load wrapper that forces map_location='cpu'
def patched_torch_load(f, map_location=None, pickle_module=pickle, **pickle_load_args):
    return _original_torch_load(f, map_location=torch.device('cpu'),
                                pickle_module=pickle_module, **pickle_load_args)

if torch.cuda.is_available():
    device = 'cuda'
    print('Device is {}'.format(device))
else:
    device = 'cpu'
    print('Device is {}'.format(device))
with open(ATOM_DICT_PATH, 'rb') as f:
    # Read the serialized object from the file
    atom_dict = pickle.load(f)
# Read the serialized object from the file
# dataset = load_data_class(dir_input + 'data_class.pkl')
dataset = load_data_class(DATASET_PATH)
n_atom = len(atom_dict)
"""Create a dataset and split it into train/dev/test."""
dataset_train = dataset[:3421]
dataset_ = dataset[3421:]
dataset_dev = dataset_[0:3]
dataset_test = dataset_
# Define the model
# Define the model
dim = 256
gnn_layer = 2
heads = 2
ngbs = 2
hidden_dim = 32
output_layer = 2
padding_size = 64
if torch.cuda.is_available():
    device = 'cuda'
    print('Device is {}'.format(device))
else:
    device = 'cpu'
    print('Device is {}'.format(device))

# def __init__(self, dim, gnn_layer, heads, ngbs, output_layer, padding_size, n_fingerprint, n_word):
k_cat_predict = K_cat_hybird_pre_model(dim=dim, gnn_layer=gnn_layer, heads=heads, ngbs=ngbs,
                                       output_layer=output_layer,
                                       n_fingerprint=n_atom, device=device).to(device)
# Replace torch.load with the wrapper
torch.load = patched_torch_load
# Load the checkpoint; nested torch.load calls also use the wrapper
data = torch.load(MODEL_CHECKPOINT_PATH,
                  map_location='cpu', weights_only=False)
# Apply the loaded parameters to the model
k_cat_predict.rxnfp_generator.model.load_state_dict(data['k_cat_predict_rxnfp_generator.model'])
k_cat_predict.load_state_dict(data['k_cat_predict'])
# Restore the original torch.load to avoid affecting later code
torch.load = _original_torch_load
##SHAP analysis
k_cat_predict.eval()
Test = Tester(device)
MAEs = ('Epoch\tTime(sec)\tRMSE_train\tR2_train\tMAE_dev\tMAE_test\tRMSE_dev\tRMSE_test\tR2_dev\tR2_test\tPearson_dev\tPearson_test')
print(MAEs)
num_parameters_group2 = 0
count = 0
data = torch.load(MODEL_CHECKPOINT_PATH,
                  map_location='cpu', weights_only=False)
test = Tester(device)
a, b, c, e, df = test.test(model=k_cat_predict, dataset=dataset_train)
PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(PREDICTIONS_PATH, index=False)
print(a, b, c, e,)
