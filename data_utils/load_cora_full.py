import os
from torch_geometric.datasets import CoraFull, CitationFull
import torch_geometric.transforms as T
import collections
import numpy as np
import torch
import pickle as pkl
from data_utils import cal_num_samples_per_classes

def shuffle_class(data, seed):
    np.random.seed(seed)
    new_classes = data.y.unique().numpy().copy()
    new_classes = np.delete(new_classes, -1)
    np.random.shuffle(new_classes)
    label_map = {old_c: new_c for old_c, new_c in zip(data.y.unique().numpy(), new_classes)}
    label_map[1000] = 1000
    data.y = torch.tensor([label_map[i] for i in data.y.numpy()], dtype=torch.long)
    return data


def load_meta(data, root_path, seed):
    data_path = os.path.join(root_path, f"meta_{seed}.pkl")
    if os.path.exists(data_path):
        with open(data_path, "rb") as f:
            meta_info = pkl.load(f)
            data.y = meta_info["y"]
            data.train_mask = meta_info["train_mask"]
            data.val_mask = meta_info["val_mask"]
            data.test_mask = meta_info["test_mask"]
    else:
        if seed is not None:
            data = shuffle_class(data, seed=seed)
            meta_info = {
                "y": data.y,
                "train_mask": data.train_mask,
                "val_mask": data.val_mask,
                "test_mask": data.test_mask,
            }

            with open(data_path, "wb") as f:
                pkl.dump(meta_info, f)

    avg_counts = cal_num_samples_per_classes(data)
    print(avg_counts)

    return data


class CoraFullDataset():

    def __init__(self, cfg, seed=None):

        self.name = "cora_full"
        self.root_path = os.path.join(cfg.proj_dir, "data", self.name)
        self.data = self.preprocess()
        self.data = load_meta(self.data, self.root_path, seed)

        self.num_base_classes = 8 # 22
        self.num_unseen_classes = 5 # 3
        self.num_total_classes = len(self.data.y.unique()) - 1
        self.num_incremental_classes = 8 # 5
        self.data.y = self.data.y.view(-1)
        self.classes = self.data.y.unique().numpy()
        print("num classes: ", self.num_total_classes)
        assert (self.num_total_classes - self.num_base_classes - self.num_unseen_classes) % self.num_incremental_classes == 0
        print("num sessions:", (self.num_total_classes - self.num_base_classes - self.num_unseen_classes) // self.num_incremental_classes+1)
        print("num nodes:", len(self.data.x))
        print("num edges:", self.data.edge_index.shape[-1])
        print("num classes:", len(self.data.y.unique()))
        print("num instances per class:", torch.unique(self.data.y[self.data.train_mask], return_counts=True)[1].numpy().mean())

    def preprocess(self):

        dataset = CitationFull(self.root_path, name="Cora", transform=T.NormalizeFeatures())
        data = dataset[0]

        label = data.y.numpy()

        label_counter = collections.Counter(label)
        selected_ids = [id for id, count in label_counter.items() if count > 150]
        np.random.shuffle(selected_ids)
        print(f"selected {len(selected_ids)} ids from {max(label) + 1}")

        mask_map = np.array([label == id for id in selected_ids])
        # set label to -1 and remap the selected id
        label = label * 0.0 - 1
        label = label.astype(np.int64)


        for newid, remap_map in enumerate(mask_map):
            label[remap_map] = newid

        label = np.where(label == -1, 1000, label)
        data.y = torch.tensor(label)

        mask_map = np.sum(mask_map, axis=0)
        mask_map = (mask_map >= 1).astype(np.int64)

        mask_index = np.where(mask_map == 1)[0]

        np.random.seed(123)
        np.random.shuffle(mask_index)

        train_mask = np.zeros_like(label)
        # train_mask[mask_index[0: 40 * len(selected_ids)]] = 1
        # val_mask = np.zeros_like(label)
        # val_mask[mask_index[40 * len(selected_ids): 60 * len(selected_ids)]] = 1
        # test_mask = np.zeros_like(label)
        # test_mask[mask_index[60 * len(selected_ids):]] = 1
        train_mask[mask_index[0: int(0.4*len(mask_index))]] = 1
        val_mask = np.zeros_like(label)
        val_mask[mask_index[int(0.4 * len(mask_index)): int(0.6 * len(mask_index))]] = 1
        test_mask = np.zeros_like(label)
        test_mask[mask_index[int(0.6 * len(mask_index)):]] = 1


        train_mask = torch.BoolTensor(train_mask)  # .cuda()
        val_mask = torch.BoolTensor(val_mask)  # .cuda()
        test_mask = torch.BoolTensor(test_mask)  # .cuda()

        data.train_mask = train_mask
        data.val_mask = val_mask
        data.test_mask = test_mask

        print(f"# classes: {len(data.y.unique())}, # train instances: {train_mask.sum()}, # val instances: {val_mask.sum()}, # test instances: {test_mask.sum()}")

        return data


if __name__ == '__main__':

    from task_utils.tools import load_config

    config = load_config('config/OGCIL/main.yml')
    dataset = CoraFullDataset(config, seed=134)
