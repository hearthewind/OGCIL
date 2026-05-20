import numpy as np
import torch
import pickle as pkl
import os


def get_datasets(config, dataset, seed):
    if dataset == "Photo":
        from data_utils.load_photo import PhotoDataset
        return PhotoDataset(config, seed=seed)
    elif dataset == "CS":
        from data_utils.load_cs import CSDataset
        return CSDataset(config, seed=seed)
    elif dataset == "Reddit":
        from data_utils.load_reddit import RedditDataset
        return RedditDataset(config, seed=seed)
    elif dataset == "Computer":
        from data_utils.load_computer import ComputerDataset
        return ComputerDataset(config, seed=seed)
    elif dataset == "CoraFull":
        from data_utils.load_cora_full import CoraFullDataset
        return CoraFullDataset(config, seed=seed)
    elif dataset == "Arxiv":
        from data_utils.load_arxiv import ArxivDataset
        return ArxivDataset(config, seed=seed)
    elif dataset == "Flicker":
        from data_utils.load_flickr import FlickrDataset
        return FlickrDataset(config, seed=seed)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def shuffle_class(data, seed):
    np.random.seed(seed)
    new_classes = data.y.unique().numpy().copy()
    np.random.shuffle(new_classes)
    label_map = {old_c: new_c for old_c, new_c in zip(data.y.unique().numpy(), new_classes)}
    data.y = torch.tensor([label_map[i] for i in data.y.numpy()], dtype=torch.long)
    return data


def split_datasets(data, seed, split_ratio=[0.4, 0.2]):
    indices = np.arange(data.y.shape[0])
    np.random.seed(seed)
    np.random.shuffle(indices)
    label = data.y.numpy()
    train_mask = np.zeros_like(label)
    train_mask[indices[0: int(split_ratio[0] * len(indices))]] = 1
    val_mask = np.zeros_like(label)
    val_mask[indices[int(split_ratio[0] * len(indices)): int((split_ratio[0]+split_ratio[1]) * len(indices))]] = 1
    test_mask = np.zeros_like(label)
    test_mask[indices[int((split_ratio[0]+split_ratio[1]) * len(indices)):]] = 1

    train_mask = torch.BoolTensor(train_mask)  # .cuda()
    val_mask = torch.BoolTensor(val_mask)  # .cuda()
    test_mask = torch.BoolTensor(test_mask)  # .cuda()

    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask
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


def cal_num_samples_per_classes(data):

    labels = data.y[data.train_mask].numpy()
    values, counts = np.unique(labels, return_counts=True)
    return np.mean(counts)
