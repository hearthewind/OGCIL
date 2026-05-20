import argparse
import os
import pandas as pd
import torch

from task_utils.main_task import Task
from task_utils.tools import load_config
from data_utils import get_datasets

PARAMS = {
    "CoraFull": {"kd_weight": 1, "ood_samples": 100, "iid_samples": 100, "ood_alpha": 5, "ood_weight": 1, "iid_weight": 1, "kl_loss_weight": 0.1, "reconst_weight": 1},
    "Photo":    {"kd_weight": 1, "ood_samples": 100, "iid_samples": 100, "ood_alpha": 5, "ood_weight": 1, "iid_weight": 1, "kl_loss_weight": 1,   "reconst_weight": 1},
    "Computer": {"kd_weight": 1, "ood_samples": 100, "iid_samples": 100, "ood_alpha": 5, "ood_weight": 1, "iid_weight": 1, "kl_loss_weight": 0.1, "reconst_weight": 0.1},
    "CS":       {"kd_weight": 1, "ood_samples": 100, "iid_samples": 100, "ood_alpha": 5, "ood_weight": 1, "iid_weight": 1, "kl_loss_weight": 10,  "reconst_weight": 0.01},
    "Arxiv":    {"kd_weight": 1, "ood_samples": 100, "iid_samples": 100, "ood_alpha": 5, "ood_weight": 1, "iid_weight": 1, "kl_loss_weight": 10,  "reconst_weight": 0.1},
}


def apply_dataset_params(config, data_name):
    """Apply per-dataset hyperparameters from PARAMS."""
    if data_name not in PARAMS:
        raise ValueError(f"No params for '{data_name}'. Add an entry to PARAMS in train.py.")
    p = PARAMS[data_name]
    config.kd_loss.current_task_weight = p["kd_weight"]
    config.kd_loss.prev_task_weight = config.kd_loss.current_task_weight
    config.pseudo_ood.alpha = p["ood_alpha"]
    config.pseudo_ood.beta = config.pseudo_ood.alpha
    config.pseudo_ood.weight = p["ood_weight"]
    config.pseudo_iid.weight = p["iid_weight"]
    config.vae.kl_loss_weight = p["kl_loss_weight"]
    config.vae.reconst_weight = p["reconst_weight"]
    config.pseudo_ood.num_samples = p["ood_samples"]
    config.pseudo_iid.num_samples = p["iid_samples"]


def run_one(config, data_name, seed, device, gnn_type, examplar_type, num_examplar):
    apply_dataset_params(config, data_name)
    config.gnn_type = gnn_type
    config.examplar_type = examplar_type
    config.examplar.budget = num_examplar

    dataset = get_datasets(config, data_name, seed=seed)
    task = Task(config, dataset, device=device, seed=seed)
    metrics = task.run()
    metrics.update({
        "seed": seed,
        "dataset": data_name,
        "gnn_type": gnn_type,
        "examplar_type": examplar_type,
        "num_examplar": num_examplar,
        "kd_weight": config.kd_loss.current_task_weight,
        "ood_alpha": config.pseudo_ood.alpha,
        "ood_weight": config.pseudo_ood.weight,
        "iid_weight": config.pseudo_iid.weight,
        "num_ood_samples": config.pseudo_ood.num_samples,
        "num_iid_samples": config.pseudo_iid.num_samples,
        "kl_loss_weight": config.vae.kl_loss_weight,
        "reconst_weight": config.vae.reconst_weight,
    })
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=str, default="123,124,125,126,127")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--datasets", type=str, default="CoraFull,Photo,Computer,CS,Arxiv")
    parser.add_argument("--examplar_type", type=str, default="CM-plus")
    parser.add_argument("--gnn_type", type=str, default="GCN")
    parser.add_argument("--num_examplars", type=str, default="5")
    args = parser.parse_args()

    device = torch.device(args.device)
    datasets = args.datasets.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    num_examplars = [int(x) for x in args.num_examplars.split(",")]

    config = load_config("config/OGCIL/main.yml")
    config.proj_dir = ""
    config.model_dir = "model_dir/OGCIL"
    if args.device == "cpu":
        config.autocast = False

    os.makedirs("outputs", exist_ok=True)

    for num_examplar in num_examplars:
        for data_name in datasets:
            rows = []
            for seed in seeds:
                metrics = run_one(
                    config, data_name, seed, device,
                    gnn_type=args.gnn_type,
                    examplar_type=args.examplar_type,
                    num_examplar=num_examplar,
                )
                rows.append(metrics)
                print(metrics)
            out_path = f"outputs/{data_name}_{args.gnn_type}_{num_examplar}_{args.examplar_type}_results.csv"
            pd.DataFrame(rows).to_csv(out_path, index=False)
            print(f"Saved {out_path}")
