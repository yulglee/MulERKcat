import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv
# GAT code
class AttentionLayer(nn.Module):
    def __init__(self,input_dim,output_dim,alpha=0.2,bias=True):
        super(AttentionLayer, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.alpha = alpha


        self.weight = nn.Parameter(torch.FloatTensor(self.input_dim, self.output_dim))
        self.weight_interact = nn.Parameter(torch.FloatTensor(self.input_dim,self.output_dim))
        self.a = nn.Parameter(torch.zeros(size=(2*self.output_dim, 1)))

        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(self.output_dim))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()


    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight.data, gain=1.414)
        nn.init.xavier_uniform_(self.weight_interact.data, gain=1.414)
        if self.bias is not None:
            self.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

    def _prepare_attentional_mechanism_input(self, x):

        Wh1 = torch.matmul(x, self.a[:self.output_dim, :])
        Wh2 = torch.matmul(x, self.a[self.output_dim:, :])
        e = F.relu(Wh1 + Wh2.T)
        # e = F.leaky_relu(Wh1 + Wh2.T, negative_slope=0.01) # 2024.6.14
        return e


    def forward(self,x,adj):

        h = torch.matmul(x, self.weight)
        e = self._prepare_attentional_mechanism_input(h)

        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj.to_dense()>0, e, zero_vec)
        attention = F.softmax(attention, dim=1)
        h_pass = torch.matmul(attention, h)

        output_data = h_pass


        # output_data = F.relu(output_data)
        output_data = F.leaky_relu(output_data, negative_slope=0.01)
        if self.bias is not None:
            output_data = output_data + self.bias

        return output_data

class Muti_head_GAT(nn.Module):
    def __init__(self, input_dim, output_dim, heads):
        super(Muti_head_GAT, self).__init__()
        self.GAT = AttentionLayer(input_dim, output_dim, alpha=0.2, bias=True)
        self.transform_layer = nn.Linear(heads*output_dim, output_dim)
        self.layer_norm = nn.LayerNorm(output_dim)
        self.list = nn.ModuleList()
        for i in torch.arange(heads):
            self.list.append(self.GAT)
    def forward(self, x, adj):
        for i, GAT_layer in enumerate(self.list):
            if i == 0:
                out_put = GAT_layer(x, adj)
            else:
                out_put = torch.concatenate((out_put, GAT_layer(x, adj)), dim=1)
        out_put = self.transform_layer(out_put)
        out_put = self.layer_norm(out_put)
        return out_put
class High_order_MGAT(nn.Module):
    def __init__(self, input_dim, output_dim, heads, num_orders):
        super(High_order_MGAT, self).__init__()
        self.high_order_MGAT = [Muti_head_GAT(input_dim, output_dim, heads=heads)]
        for i in np.arange(num_orders):
            self.high_order_MGAT.append(Muti_head_GAT(output_dim, output_dim, heads=heads))
        self.high_order_MGAT = nn.ModuleList(self.high_order_MGAT)

    def from_pretrained(self, model_file):
        # self.gnn = GNN(self.num_layer, self.emb_dim, JK = self.JK, drop_ratio = self.drop_ratio)
        self.high_order_MGAT.load_state_dict(torch.load(model_file))

    def forward(self,x, adj):
        for i, layer in enumerate(self.high_order_MGAT):
            if i == 0:
                out_put = layer(x, adj)
            else:
                out_put = layer(out_put, adj)
        return out_put
