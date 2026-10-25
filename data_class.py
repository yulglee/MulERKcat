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

        if self.substrate_set is not None:
            self.sub_smiles_list = self.substrate_set[-1]
        else:
            self.sub_smiles_list = None

        if self.product_set is not None:
            self.pro_smiles_list = self.product_set[-1]
        else:
            self.pro_smiles_list = None
        self.mol_set_class(substrate_set=self.substrate_set, product_set=self.product_set)
        #----------------------------
        if substrate__H_set is not None:
            self.substrate_H = []
            self.sub_H_smiles_list = substrate__H_set[-1]
        else:
            substrate__H_set = None
        if product_H_set is not None:
            self.product_H = []
            self.pro_H_smiles_list = product_H_set[-1]
        else:
            product_H_set = None
        self.mol_H_set_class(substrate_set=substrate__H_set, product_set=product_H_set)


        # detail data
        if self.product is not None:
            self.product_num = len(self.product)
        else:
            self.product_num = 0
        if self.substrate is not None:
            self.substrate_num = len(self.substrate)
        else:
            self.substrate_num = 0

    def mol_set_class(self,substrate_set, product_set=None):
        if substrate_set is not None:
            for i, single_sub in enumerate(substrate_set[:-1]):
                self.substrate.append(chemical(single_sub, self.sub_smiles_list[i]))
        else:
            self.substrate = None
        if product_set is not None:
            for i, single_pro in enumerate(product_set[:-1]):
                self.product.append(chemical(single_pro, self.pro_smiles_list[i]))
        else:
            self.product = None
    def mol_H_set_class(self,substrate_set, product_set=None):
        if substrate_set is not None:
            for i, single_sub in enumerate(substrate_set[:-1]):
                self.substrate_H.append(chemical(single_sub, self.sub_H_smiles_list[i]))
        else:
            self.substrate_H = None

        if product_set is not None:
            for i, single_pro in enumerate(product_set[:-1]):
                self.product_H.append(chemical(single_pro, self.pro_H_smiles_list[i]))
        else:
            self.product_H = None


    def add_attribute(self, attr_name, attr_value):
        # Add attributes dynamically
        setattr(self, attr_name, attr_value)
