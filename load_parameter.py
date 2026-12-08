import pandas as pd
import math
import numpy as np
import torch
from sklearn.metrics import mean_squared_error,r2_score
from scipy.stats import pearsonr
from tqdm import tqdm
class Tester(object):
    def __init__(self, device):
        self.device = device
    def test(self, model, dataset):
        N = len(dataset)
        SAE = 0  # sum absolute error.
        testY, testPredict = [], []
        results = []
        for i, data in enumerate(tqdm(dataset,  desc='Test datasets', unit='data')):
            pass
            # kcat_values = data.kcat_ture_value
            # sequence = data.en_pro_seq_index
            # substrates = data.substrate
            # products = data.product
            # kcat_values = torch.FloatTensor(kcat_values).to(self.device)
            kcat_values = data.kcat_true_value
            substrates = data.substrate
            products = data.product
            kcat_values = torch.FloatTensor([kcat_values])
            kcat_values = torch.FloatTensor(kcat_values).to(self.device)
            model.eval()
            with torch.no_grad():
                 pre_value = model(data, substrates, products)
            correct_values = kcat_values.to('cpu').data.numpy()
            kcat_values = correct_values
            predicted_values = pre_value[0].to('cpu').data.numpy()
            correct_values = math.log10(correct_values)
            SAE += np.abs(predicted_values-correct_values)
            testY.append(correct_values)
            testPredict.append(predicted_values)
            results.append({
                'kcat_values': kcat_values[0],
                'correct_values(log10)': correct_values,
                'predicted_values(log10)': predicted_values
            })

        MAE = SAE / N  # mean absolute error.
        rmse = np.sqrt(mean_squared_error(testY, testPredict))
        corr = self.pearson_correlation_coefficient(data1=testY, data2=testPredict)
        r2 = r2_score(testY, testPredict)
        df = pd.DataFrame(results)
        return MAE, rmse, r2, corr, df

    def save_MAEs(self, MAEs, filename):
        with open(filename, 'a') as f:
            f.write('\t'.join(map(str, MAEs)) + '\n')

    def save_model(self, model, filename):
        torch.save(model.state_dict(), filename)

    def pearson_correlation_coefficient(self, data1, data2):
        data1 = np.array(data1)
        data2 = np.array(data2)
        corr, _ = pearsonr(data1, data2)
        return corr
