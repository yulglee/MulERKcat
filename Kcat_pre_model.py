from project_paths import ESM_CHECKPOINT_PATH, RXNFP_CHECKPOINT_PATH
from get_reaction_str import *
import esm
from boss import *
from GNN_pre import *
from GIN_two_output import *
import pickle
class multi_head_attention(nn.Module):
    def __init__(self, dim, heads=1):
        super(multi_head_attention, self).__init__()
        self.heads = heads
        self.layer_norm = nn.LayerNorm(dim)
        self.linear = nn.Linear(dim, dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.mht = nn.MultiheadAttention(embed_dim=dim, num_heads=heads)

    def forward(self, x1, x2):
        res1 = x1.unsqueeze(dim=0)
        res2 = x2.unsqueeze(dim=0)
        # Map representations into the same feature space
        # x1 = self.layer_norm(self.linear(x1)).unsqueeze(dim=0)
        # x2 = self.layer_norm(self.linear(x2)).unsqueeze(dim=0) # GNN outputs are already layer-normalized in their respective modules
        x1 = x1.unsqueeze(dim=0)
        x2 = x2.unsqueeze(dim=0)
        # x1
        q1 = self.q(x1).permute(1, 0, 2)
        k1 = self.k(x1).permute(1, 0, 2)
        v1 = self.v(x1).permute(1, 0, 2)
        # x2
        q2 = self.q(x2).permute(1, 0, 2)
        k2 = self.k(x2).permute(1, 0, 2)
        v2 = self.v(x2).permute(1, 0, 2)


        out_put1 = self.mht(q1, k2, v2)[0].permute(1, 0, 2) + res1
        out_put2 = self.mht(q2, k1, v1)[0].permute(1, 0, 2) + res2
        return out_put1.squeeze(dim=0), out_put2.squeeze(dim=0)

class pre_multi_head_attention(nn.Module):
    def __init__(self, dim, heads=1):
        super(pre_multi_head_attention, self).__init__()
        self.heads = heads
        self.layer_norm = nn.LayerNorm(dim)
        self.linear = nn.Linear(dim, dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.mht = nn.MultiheadAttention(embed_dim=dim, num_heads=heads)

    def forward(self, x1, x2):
        res1 = x1.unsqueeze(dim=0)
        res2 = x2.unsqueeze(dim=0)
        # Map representations into the same feature space
        x1 = self.layer_norm(self.linear(x1)).unsqueeze(dim=0)
        x2 = self.layer_norm(self.linear(x2)).unsqueeze(dim=0) # GNN outputs are already layer-normalized in their respective modules
        # x1
        q1 = self.q(x1).permute(1, 0, 2)
        k1 = self.k(x1).permute(1, 0, 2)
        v1 = self.v(x1).permute(1, 0, 2)
        # x2
        q2 = self.q(x2).permute(1, 0, 2)
        k2 = self.k(x2).permute(1, 0, 2)
        v2 = self.v(x2).permute(1, 0, 2)


        out_put1 = self.mht(q1, k2, v2)[0].permute(1, 0, 2) + res1
        out_put2 = self.mht(q2, k1, v1)[0].permute(1, 0, 2) + res2
        return out_put1.squeeze(dim=0), out_put2.squeeze(dim=0)

class ESM_2_pretrained(nn.Module):
    def __init__(self, dim, device='cuda', fine_tuning=True):
        super(ESM_2_pretrained, self).__init__()
        self.fine_tuning = fine_tuning
        self.device = device
        self.model, self.alphabet = esm.pretrained.esm2_t33_650M_UR50D()
        self.batch_converter = self.alphabet.get_batch_converter()
        self.model = self.model.to(device=self.device)

        if self.fine_tuning == True:
            for param in self.model.parameters():
                param.requires_grad = True
        else:
            self.model.eval()
    def forward(self, pro_seq):
        data = [("protein", pro_seq)]
        batch_labels, batch_strs, batch_tokens = self.batch_converter(data)
        results = self.model(batch_tokens.to(device=self.device), repr_layers=[33], return_contacts=True)
        token_representations = results["representations"][33]
        return token_representations


class all_atom_link(nn.Module):
    def __init__(self, dim, gnn_layer, heads, ngbs, output_layer, n_fingerprint, device):
        super(all_atom_link, self).__init__()
        self.device = device
        self.gnn_layer = gnn_layer
        self.output_layer = output_layer
        self.heads = heads
        self.ngb = ngbs
        self.d_model = dim
        self.embed_atom = nn.Embedding(n_fingerprint, dim)
        # Substrate molecular fingerprint encoder
        self.fingerprints_encoding = nn.Linear(1024, dim)
        # Substrate molecular graph encoding
        self.sub_GIN = GNN_graphpred(num_layer=3, emb_dim=256, JK='last', drop_ratio=0, graph_pooling='mean', gnn_type='gin')
        self.Sub_multi_head_GAT = High_order_MGAT(input_dim=dim, output_dim=dim, num_orders=2, heads=1)

        # Product molecular graph encoding
        self.Product_multi_head_GAT = High_order_MGAT(input_dim=dim, output_dim=dim, num_orders=2, heads=1)
        self.Product_GIN = GNN_graphpred(num_layer=3, emb_dim=256, JK='last', drop_ratio=0,
                                     graph_pooling='mean', gnn_type='gin')
        # self.Product_GIN.load_state_dict(torch.load('layer_parameter/sub_GIN_epoch_12.pth', map_location=device))
        self.Product_read_layer = nn.Sequential(nn.Linear(heads * dim, dim))
        # Cross-attention
        self.gat_mha = multi_head_attention(dim=dim, heads=4)
        self.gin_mha = multi_head_attention(dim=dim, heads=4)
        self.pre_mha = pre_multi_head_attention(dim=dim, heads=4)
        # Predict the interaction coefficient
        self.interact = nn.Sequential(nn.LayerNorm(dim * 6),
                                      nn.Linear(dim * 6, dim * 3),
                                      nn.ReLU(),
                                      nn.Linear(dim * 3, 1))


    def sub_multi_GAT_embedding(self, x, adj):
        out_put = self.Sub_multi_head_GAT(x=x, adj=adj)
        return out_put

    def product_multi_GAT_embedding(self, x, adj):
        out_put = self.Product_multi_head_GAT(x=x, adj=adj)
        return out_put

    def generate_all_link_message(self, adj_list):
        # generate subs_link
        block_diag_tensor = adj_list[0].to(self.device)
        # Construct a block-diagonal tensor with torch.block_diag()
        for i in adj_list[1:]:
            block_diag_tensor = torch.block_diag(block_diag_tensor, i.to(self.device)).to(self.device)
        subs_link_adj = block_diag_tensor
        # generate super_node_subs_link
        size = subs_link_adj.size(0)
        identity_matrix = torch.eye(size, device=self.device)
        super_link_adj = F.pad(identity_matrix, (0, 1, 0, 1), mode='constant', value=1)

        return subs_link_adj, super_link_adj

class K_cat_hybird_pre_model(nn.Module):
    def __init__(self, dim, gnn_layer, heads, ngbs, output_layer, n_fingerprint,device):
        super(K_cat_hybird_pre_model, self).__init__()
        self.device = device
        # Protein encoding
        self.ESM_2 = ESM_2_pretrained(dim=dim, device=self.device, fine_tuning=True)
        self.linear = nn.Linear(1280, dim)
        for param in self.linear.parameters():
            param.requires_grad = False

        with open(ESM_CHECKPOINT_PATH, 'rb') as file:  # 'rb' opens the file in binary read mode
            data = pickle.load(file)
        model_state_dict = data['model_state_dict']
        keys_to_remove = ["FFN.0.weight", "FFN.0.bias", "FFN.2.weight", "FFN.2.bias"]
        # Remove the "ESM_2." prefix from state dictionary keys
        new_model_state_dict = {}
        for key in model_state_dict.keys():
            new_key = key.replace('ESM_2.', '')  # Remove the "ESM_2." prefix
            new_model_state_dict[new_key] = model_state_dict[key]
        # Remove the specified parameters from the new dictionary
        for key in keys_to_remove:
            if key in new_model_state_dict:
                new_model_state_dict.pop(key)
        self.ESM_2.load_state_dict(new_model_state_dict)
        # Chemical reaction encoding
        model, tokenizer = get_default_model_and_tokenizer()
        self.rxnfp_generator = RXNBERTFingerprintGenerator(model, tokenizer)  # Encoder layers are not listed here
        dict = torch.load(
            RXNFP_CHECKPOINT_PATH,
            map_location=self.device)
        checkpoint = dict['rxnfp_state_dict']
        self.rxnfp_generator.model.load_state_dict(checkpoint)
        # Encode information exchange across molecules
        self.all_atom_pass = all_atom_link(dim, gnn_layer, heads, ngbs, output_layer, n_fingerprint,device)

    def forward(self, data_sample, substrates, products=None):
        # Load molecular fingerprints
        sub_finger_bina = torch.FloatTensor(data_sample.sub_reaction_fingerprint).to(self.device)
        pro_finger_bina = torch.FloatTensor(data_sample.pro_reaction_fingerprint).to(self.device)
        # Encode molecular fingerprints:
        sub_finger_feature = self.all_atom_pass.fingerprints_encoding(sub_finger_bina.unsqueeze(dim=0))
        pro_finger_feature = self.all_atom_pass.fingerprints_encoding(pro_finger_bina.unsqueeze(dim=0))
        # Product encoding
        # out = model(x, edge_index, edge_attr, torch.tensor([0]))
        chemical_vector_list = []
        chemical_inner_list = []
        link_list = []
        for i, substrate in enumerate(substrates):
            atom_index = torch.LongTensor(substrate.atom_index).to(self.device)
            atom_adj = torch.FloatTensor(substrate.atom_adj).to(self.device)
            atom_vectors = self.all_atom_pass.embed_atom(atom_index).to(self.device)
            edge_index =  substrate.edge_index.to(self.device)
            edge_attr = substrate.edge_attr.to(self.device)
            _, chemical_inner_vector = self.all_atom_pass.sub_GIN(atom_vectors, edge_index, edge_attr, torch.tensor([0]).to(self.device))
            chemical_vector_list.append(atom_vectors)
            chemical_inner_list.append(chemical_inner_vector)
            link_list.append(atom_adj)
        subs_vector = torch.concatenate(chemical_vector_list, dim=0)
        subs_inner_vector = torch.concatenate(chemical_inner_list, dim=0)
        super_sub_feature_matrix = torch.concatenate((subs_vector, sub_finger_feature), dim=0)
        subs_link_adj, super_subs_link_adj = self.all_atom_pass.generate_all_link_message(adj_list=link_list)
        sub_all_pair_pass = self.all_atom_pass.sub_multi_GAT_embedding(x=super_sub_feature_matrix, adj=super_subs_link_adj)
        # Enzyme encoding
        # seq_vectors = self.embed_enm(torch.LongTensor(sequence).to(self.device))
        seq_vectors = self.linear(self.ESM_2(data_sample.pro_seq[:1000])).squeeze(dim=0)

        if products is not None:
            chemical_vector_list = []
            chemical_inner_list = []
            link_list = []
            for i, product in enumerate(products):
                atom_index = torch.LongTensor(product.atom_index).to(self.device)
                atom_adj = torch.FloatTensor(product.atom_adj).to(self.device)
                atom_vectors = self.all_atom_pass.embed_atom(atom_index)
                edge_index = product.edge_index.to(self.device)
                edge_attr = product.edge_attr.to(self.device)
                _, chemical_inner_vector = self.all_atom_pass.Product_GIN(atom_vectors, edge_index,
                                                                   edge_attr, torch.tensor([0]).to(self.device))
                chemical_inner_list.append(chemical_inner_vector)
                chemical_vector_list.append(atom_vectors)
                link_list.append(atom_adj)
            products_vector = torch.concatenate(chemical_vector_list, dim=0)
            products_inner_vector = torch.concatenate(chemical_inner_list, dim=0)
            super_pro_feature_matrix = torch.concatenate((products_vector, pro_finger_feature), dim=0)
            pros_link_adj, super_pros_link_adj = self.all_atom_pass.generate_all_link_message(adj_list=link_list)
            pro_all_pair_pass = self.all_atom_pass.product_multi_GAT_embedding(x=super_pro_feature_matrix, adj=super_pros_link_adj)
        else:
            pro_all_pair_pass = torch.zeros_like(sub_all_pair_pass).to(self.device)
            products_vector = torch.zeros_like(subs_vector).to(self.device)
            mix_pro_vector = torch.zeros_like(sub_all_pair_pass)
        # GIN encoding
        sub_inner, product_inner = self.all_atom_pass.gin_mha(subs_inner_vector, products_inner_vector)
        subs_max_inner = self.all_atom_pass.sub_GIN.read_out_function(sub_inner, torch.tensor([0]).to(self.device))
        product_max_inner = self.all_atom_pass.Product_GIN.read_out_function(product_inner,
                                                                             torch.tensor([0]).to(self.device))
        # GAT
        sub_super, product_super = self.all_atom_pass.gat_mha(sub_all_pair_pass, pro_all_pair_pass)
        sub_all_pair_pass = sub_super[-1, :]
        pro_all_pair_pass = product_super[-1, :]
        # Reaction encoding
        reaction_function = get_reaction_list(c1=substrates, c2=products)
        reaction_vector = self.rxnfp_generator.convert_all(reaction_function)
        # pre_trained_cross
        seq_vectors, reaction_vector = self.all_atom_pass.pre_mha(seq_vectors, reaction_vector)
        mix_enzyme_vector = torch.max(seq_vectors, dim=0).values.unsqueeze(dim=0)
        reaction_vector = torch.max(reaction_vector, dim=0).values.unsqueeze(dim=0)
        # interact
        all_features = torch.concatenate(
            (torch.Tensor(reaction_vector).to(self.device), mix_enzyme_vector,subs_max_inner, product_max_inner,
             sub_all_pair_pass.unsqueeze(dim=0), pro_all_pair_pass.unsqueeze(dim=0)), dim=1)
        out = self.all_atom_pass.interact(all_features)
        return out.squeeze(dim=0)
