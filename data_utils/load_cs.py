import os
import torch_geometric.transforms as T
import numpy as np
import torch
from torch_geometric.datasets import Coauthor
from data_utils import load_meta, split_datasets
import pickle as pkl


class CSDataset():

    def __init__(self, cfg, seed=None):

        self.name = "CS"
        self.root_path = os.path.join(cfg.proj_dir, "data", self.name)

        self.data = self.preprocess()
        self.data = load_meta(self.data, self.root_path, seed)

        self.num_base_classes = 4 # 8
        self.num_unseen_classes = 3 # 1
        self.num_total_classes = len(self.data.y.unique())
        self.num_incremental_classes = 4 # 3
        self.data.y = self.data.y.view(-1)
        self.classes = self.data.y.unique().numpy()
        print("num classes:", self.num_total_classes)
        assert (self.num_total_classes - self.num_base_classes - self.num_unseen_classes) % self.num_incremental_classes == 0
        print("num sessions:", (self.num_total_classes - self.num_base_classes - self.num_unseen_classes) // self.num_incremental_classes+1)
        print("num nodes:", len(self.data.x))
        print("num edges:", self.data.edge_index.shape[-1])
        print("num classes:", len(self.data.y.unique()))
        print("num instances per class:", torch.unique(self.data.y[self.data.train_mask], return_counts=True)[1].numpy().mean())

    def preprocess(self):

        #dataset = CoraFull(self.root_path, transform=T.NormalizeFeatures())
        #dataset = Amazon(self.root_path, name="Cora", transform=T.NormalizeFeatures())
        dataset = Coauthor(root=self.root_path, name="CS", transform=T.NormalizeFeatures())

        data = dataset[0]

        label = data.y.numpy()

        data.y = torch.tensor(label)

        data = split_datasets(data, 123, split_ratio=[0.4, 0.2])

        print(f"# classes: {len(data.y.unique())}, # train instances: {data.train_mask.sum()}, # val instances: {data.val_mask.sum()}, # test instances: {data.test_mask.sum()}")

        return data


if __name__ == '__main__':

    from task_utils.tools import load_config

    config = load_config('config/OGCIL/main.yml')
    dataset = CSDataset(config)
