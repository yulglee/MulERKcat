import numpy as np
def get_reaction(smiles_list):
    # Initialize an empty string
    combined_molecule = ''
    # Join molecular SMILES strings one at a time
    for molecule in smiles_list:
        # Separate subsequent molecules with a dot
        if combined_molecule:
            combined_molecule += f'.{molecule}'
        else:
            combined_molecule = molecule
    return  combined_molecule

def get_reaction_list(c1, c2):
    c1_num = len(c1)
    c2_num = len(c2)
    c1_smiles_list = []
    c2_smiles_list = []
    for i in np.arange(c1_num):
        c1_smiles_list.append(c1[i].mol_smiles)
    for i in np.arange(c2_num):
        c2_smiles_list.append(c2[i].mol_smiles)
    sub_list = get_reaction(c1_smiles_list)
    pro_list = get_reaction(c2_smiles_list)
    reaction_str = sub_list + '>>' + pro_list
    return reaction_str
