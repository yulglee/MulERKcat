import pickle
import ast
class chemical():
    def __init__(self, mol_information, mol_smiles):
        self.mol_smiles = mol_smiles
        self.atom_index = mol_information[0]
        self.atom_adj = mol_information[1]

    def add_attribute(self, attr_name, attr_value):
        # Add attributes dynamically
        setattr(self, attr_name, attr_value)


#
class data():
    def __init__(self, pro_seq, kcat_true_value, substrate_set, product_set, substrate__H_set=None, product_H_set=None):
        # define_data
        self.pro_seq = pro_seq
        self.kcat_true_value = kcat_true_value
        # self.en_pro_seq_index = data_sample[2]
        self.product_set = product_set
        self.substrate_set = substrate_set
        #mol class
        self.substrate = []
        self.product = []
        self.mol_set_class(substrate_set=self.substrate_set, product_set=self.product_set)
        if substrate__H_set is not None and product_H_set is not None:
            self.substrate_H = []
            self.product_H = []
            self.mol_H_set_class(substrate_set=substrate__H_set, product_set=product_H_set)

        # detail data
        self.sub_smiles_list = ast.literal_eval(self.substrate_set[-1])
        self.pro_smiles_list = ast.literal_eval(self.product_set[-1])
        self.product_num = len(self.product)
        self.substrate_num = len(self.substrate)

    def mol_set_class(self,substrate_set, product_set=None):
        for i, single_sub in enumerate(substrate_set[:-1]):
            self.substrate.append(chemical(single_sub, self.sub_smiles_list[i]))
        if product_set is not None:
            for i, single_pro in enumerate(product_set[:-1]):
                self.product.append(chemical(single_pro, self.pro_smiles_list[i]))
    def mol_H_set_class(self,substrate_set, product_set=None):
        for i, single_sub in enumerate(substrate_set[:-1]):
            self.substrate_H.append(chemical(single_sub, self.sub_smiles_list[i]))
        if product_set is not None:
            for i, single_pro in enumerate(product_set[:-1]):
                self.product_H.append(chemical(single_pro, self.pro_smiles_list[i]))


    def add_attribute(self, attr_name, attr_value):
        # Add attributes dynamically
        setattr(self, attr_name, attr_value)

def load_data_class(path):
    with open(path, 'rb') as file1:
        # Read the serialized object from the file
        dataset = pickle.load(file1)
    return dataset
