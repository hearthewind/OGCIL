import torch.nn.functional as F
import torch
from torch_geometric.nn import global_add_pool, global_max_pool
from torch_geometric.nn import global_mean_pool, GATConv
from backbones.act import act


class GAT(torch.nn.Module):
    def __init__(self, input_dim, hid_dim=None, out_dim=None, n_heads=1, num_layer=3, vae=False, JK="last", drop_ratio=0, pool='mean'):
        super().__init__()

        GraphConv = GATConv
  
        if hid_dim is None:
            hid_dim = int(0.618 * input_dim)  # "golden cut"
        if out_dim is None:
            out_dim = hid_dim
        if num_layer < 2:
            raise ValueError('GNN layer_num should >=2 but you set {}'.format(num_layer))
        elif num_layer == 2:
            self.conv_layers = torch.nn.ModuleList([GraphConv(input_dim, hid_dim, heads=n_heads, concat=False), GraphConv(hid_dim, out_dim, heads=n_heads, concat=False)])
        else:
            layers = [GraphConv(input_dim, hid_dim, heads=n_heads, concat=False)]
            for i in range(num_layer - 2):
                layers.append(GraphConv(hid_dim, hid_dim, heads=n_heads, concat=False))
            layers.append(GraphConv(hid_dim, out_dim, heads=n_heads, concat=False))
            self.conv_layers = torch.nn.ModuleList(layers)

        self.vae = vae
        if self.vae:
            self.std_gat = GraphConv(hid_dim, out_dim, heads=n_heads, concat=False)

        self.JK = JK
        self.drop_ratio = drop_ratio
        # Different kind of graph pooling
        if pool == "sum":
            self.pool = global_add_pool
        elif pool == "mean":
            self.pool = global_mean_pool
        elif pool == "max":
            self.pool = global_max_pool
        else:
            raise ValueError("Invalid graph pooling type.")

    def forward(self, x, edge_index, edge_attr=None, batch = None, return_kl=False):
        h_list = [x]
        for idx, conv in enumerate(self.conv_layers[0:-1]):
            x = conv(x, edge_index, edge_attr=edge_attr)
            x = act(x)
            x = F.dropout(x, self.drop_ratio, training=self.training)
            h_list.append(x)
        mu = self.conv_layers[-1](x, edge_index, edge_attr=edge_attr)

        if self.vae is True:
            log_std = self.std_gat(x, edge_index, edge_attr=edge_attr)
            std = torch.exp(log_std)
            rand = torch.randn_like(mu)

        if self.vae and self.training:
            h = mu + rand * std
            kl = -log_std + 0.5 * (std ** 2 + mu ** 2 - 1)
        else:
            h = mu
            kl = mu * 0.0

        h_list.append(h)

        if self.JK == "last":
            node_emb = h_list[-1]
        elif self.JK == "sum":
            h_list = [h.unsqueeze_(0) for h in h_list]
            node_emb = torch.sum(torch.cat(h_list[1:], dim=0), dim=0)[0]
        
        if batch == None:
            return_out = node_emb
        else:
            graph_emb = self.pool(node_emb, batch.long())
            return_out =  graph_emb

        if self.vae and return_kl:
            return return_out, kl
        else:
            return return_out

    def decode(self, z, edge_label_index):
        return (z[edge_label_index[0]] * z[edge_label_index[1]]).sum(dim=-1)
    
    def decode_all(self, z):
        prob_adj = z @ z.t()
        return (prob_adj > 0).nonzero(as_tuple=False).t()