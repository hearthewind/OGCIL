import os
import torch
import torch.serialization
import torch_geometric.transforms as T
from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
from torch_geometric.data.storage import GlobalStorage

# OGB caches PyG objects via torch.load; PyTorch 2.6+ defaults weights_only=True.
torch.serialization.add_safe_globals([DataEdgeAttr, DataTensorAttr, GlobalStorage])

from ogb.nodeproppred import PygNodePropPredDataset
import pandas as pd
from torch_geometric.utils import to_undirected
import numpy as np
from data_utils import load_meta


class ArxivDataset():

    def __init__(self, cfg, seed=None):

        self.name = "Arxiv"
        self.root_path = os.path.join(cfg.proj_dir, "data", self.name)

        if not cfg.use_text:
            self.data, _ = self.preprocess(use_text=False)
        else:
            self.data, self.text = self.preprocess(use_text=True)

        self.data = load_meta(self.data, self.root_path, seed)

        self.num_base_classes = 9 # 20
        self.num_unseen_classes = 4 # 4
        self.num_total_classes = len(self.data.y.unique())
        self.num_incremental_classes = 9 # 4
        self.classes = self.data.y.unique().numpy()
        print("num classes:", self.num_total_classes)
        assert (self.num_total_classes - self.num_base_classes - self.num_unseen_classes) % self.num_incremental_classes == 0
        print("num sessions:", (self.num_total_classes - self.num_base_classes - self.num_unseen_classes) // self.num_incremental_classes+1)
        print("num nodes:", len(self.data.x))
        print("num edges:", self.data.edge_index.shape[-1])
        print("num classes:", len(self.data.y.unique()))
        print("num instances per class:", torch.unique(self.data.y[self.data.train_mask], return_counts=True)[1].numpy().mean())

    def preprocess(self, use_text=False):
        dataset = PygNodePropPredDataset(
            name='ogbn-arxiv', transform=T.ToSparseTensor(), root=self.root_path)
        data = dataset.data

        idx_splits = dataset.get_idx_split()
        train_mask = torch.zeros(data.num_nodes).bool()
        val_mask = torch.zeros(data.num_nodes).bool()
        test_mask = torch.zeros(data.num_nodes).bool()
        train_mask[idx_splits['train']] = True
        val_mask[idx_splits['valid']] = True
        test_mask[idx_splits['test']] = True
        data.train_mask = train_mask
        data.val_mask = val_mask
        data.test_mask = test_mask
        data.y = data.y.view(-1)

        data.edge_index = to_undirected(data.edge_index)

        print(f"# classes: {len(data.y.unique())}, # train instances: {data.train_mask.sum()}, # val instances: {data.val_mask.sum()}, # test instances: {data.test_mask.sum()}")

        if not use_text:
            return data, None

        text = self.get_raw_text_arxiv()

        label2text = pd.read_csv(os.path.join(self.root_path, "ogbn_arxiv_orig/label2text.csv"))
        classes = label2text['arxiv category'].apply(lambda x: 'cs.' + x.split(' ')[-1]).tolist()
        short_labels = [classes[y.item()] for y in data.y]
        # eg., Artificial Intelligence
        classes = label2text['answer'].tolist()
        full_labels = [classes[y.item()] for y in data.y]

        text_df = pd.DataFrame(text, columns=['text'])
        text_df['node_id'] = np.arange(data.num_nodes)
        text_df['short_label'] = short_labels
        text_df['full_label'] = full_labels
        return data, text_df

    def get_raw_text_arxiv(self):
        nodeidx2paperid = pd.read_csv(os.path.join(self.root_path, "ogbn_arxiv/mapping/nodeidx2paperid.csv.gz"), compression='gzip')
        raw_text = pd.read_csv(os.path.join(self.root_path, 'ogbn_arxiv_orig/titleabs.tsv'), sep='\t', header=None,
                               names=['paper id', 'title', 'abs'], skiprows=1)

        df = pd.merge(nodeidx2paperid, raw_text, on='paper id')
        text = []
        for ti, ab in zip(df['title'], df['abs']):
            t = 'Title: ' + ti + '\n' + 'Abstract: ' + ab
            text.append(t)

        return text


if __name__ == '__main__':

    from task_utils.tools import load_config

    config = load_config('../config/openset_lifelong/main.yml')

    ArxivDataset(config, seed=123)