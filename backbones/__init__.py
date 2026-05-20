from backbones.GCN import GCN
from backbones.GAT import GAT
from backbones.GraphTransformer import GraphTransformer


def initialize_gnn_encoder(cfg):

    if cfg.gnn_type == 'GAT':
        gnn = GAT(input_dim=cfg.input_dim, hid_dim=cfg.backbone.hidden_dim, num_layer=cfg.backbone.n_gnn_layers, vae=False, n_heads=cfg.backbone.n_heads)
    elif cfg.gnn_type == 'GCN':
        gnn = GCN(input_dim=cfg.input_dim, hidden_dim=cfg.backbone.hidden_dim, num_layer=cfg.backbone.n_gnn_layers, vae=False)
    elif cfg.gnn_type == 'GraphTransformer':
        gnn = GraphTransformer(input_dim=cfg.input_dim, hid_dim=cfg.backbone.hidden_dim, num_layer=cfg.backbone.n_gnn_layers)
    else:
        raise ValueError(f"Unsupported GNN type: {cfg.gnn_type}")
    return gnn

