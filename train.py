from project_paths import ATOM_DICT_PATH, DATASET_PATH, METRICS_PATH
import random
import timeit
import math
import os
from tqdm import tqdm
from load_data import *
from Kcat_pre_model import *
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error,r2_score

def pearson_correlation_coefficient(data1, data2):
    data1 = np.array(data1).flatten()  # Flatten the data to avoid nested arrays
    data2 = np.array(data2).flatten()

    if data1.ndim != 1 or data2.ndim != 1:
        raise ValueError("输入数据必须是一维数组")

    corr, _ = pearsonr(data1, data2)
    return corr
def fix_seed(seed):  # Seed the random number generators consistently for reproducibility.
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
fix_seed(3407)
#
with open(ATOM_DICT_PATH, 'rb') as f:
    # Read the serialized object from the file
    atom_dict = pickle.load(f)
# Read the serialized object from the file
# dataset = load_data_class(dir_input + 'data_class.pkl')
dataset = load_data_class(DATASET_PATH)
n_atom = len(atom_dict)

"""Use the original first 3421 samples for training."""
dataset_train = dataset[:3421]

dim = 256
gnn_layer = 2
heads = 2
ngbs = 2
output_layer = 2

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
"""Set a model."""
print('Training...')
MAEs = ('Epoch\tTime(sec)\tRMSE_train\tR2_train\tPearson_train')
print(MAEs)
num_parameters_group2 = 0
count = 0
# Configure parameter freezing
for p in k_cat_predict.rxnfp_generator.model.parameters():
    num_parameters_group2 += 1
fine_tune_layer = num_parameters_group2  # Original note: the last two parameter groups are unused and have no gradients (effective unfrozen count: 5-2)
keep_layer = num_parameters_group2 - fine_tune_layer
for param in k_cat_predict.rxnfp_generator.model.parameters():
    count += 1
    if count <= keep_layer:
        param.requires_grad = False
    else:
        param.requires_grad = True
# Configure the optimizer
optimal_function = torch.optim.Adam([
    {'params': k_cat_predict.ESM_2.parameters(), 'lr': 0.000004},
    {'params': k_cat_predict.rxnfp_generator.model.parameters(), 'lr': 0.0000004},
    {'params': k_cat_predict.all_atom_pass.parameters(), 'lr': 0.000004},
    {'params': k_cat_predict.linear.parameters(), 'lr': 0.000004},
])
loss_function = nn.MSELoss()

rmse_train_list = []
#
pcc_train_list = []
#-
r2_train_list = []


start = timeit.default_timer()
for epoch in np.arange(50):
    np.random.shuffle(dataset_train)
    trainCorrect, trainPredict = [], []
    for i, dataset in enumerate(tqdm(dataset_train, desc='Processing datasets', unit='dataset')):
        pass
        loss_total = 0
        kcat_values = dataset.kcat_true_value
        substrates = dataset.substrate
        products = dataset.product
        kcat_values = torch.FloatTensor([kcat_values]).to(device)
        k_cat_predict.train()
        k_cat_predict.zero_grad()
        "data_sample, substrates, sequence=None, products"
        pre_value = k_cat_predict(data_sample=dataset, substrates=substrates, products=products)
        loss = loss_function(torch.log10(kcat_values), pre_value)
        correct_values = kcat_values.to('cpu').data.numpy()
        predicted_values = pre_value.to('cpu').data.numpy()
        loss.backward()
        optimal_function.step()
        loss_total += loss.to('cpu').data.numpy()
        correct_values = math.log10(correct_values)
        trainCorrect.append(correct_values)
        trainPredict.append(predicted_values)
    rmse_train = np.sqrt(mean_squared_error(trainCorrect, trainPredict))
    r2_train = r2_score(trainCorrect, trainPredict)
    pcc_train = pearson_correlation_coefficient(trainCorrect, trainPredict)

    rmse_train_list.append(rmse_train)
    # -
    r2_train_list.append(r2_train)
    #
    pcc_train_list.append(pcc_train)

    end = timeit.default_timer()
    time = end - start
    MAEs = [epoch, time, rmse_train, r2_train, pcc_train]
    print('\t'.join(map(str, MAEs)))

df = pd.DataFrame({
    'RMSE_train': rmse_train_list,
    'R2_train': r2_train_list,
    'PCC_train':pcc_train_list,
})

METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(METRICS_PATH, index=False)
