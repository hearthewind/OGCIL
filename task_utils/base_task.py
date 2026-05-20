from task_utils.torch_framework import PyTorchAlgorithm, save_model, load_model
import torch
from torch_geometric.data import Data
from task_utils.evaluation import *
from backbones import initialize_gnn_encoder
from sklearn.metrics import f1_score
import random
import numpy as np


class Task(PyTorchAlgorithm):

    def __init__(self, cfg, dataset, seed=None, device=None, runner_type="OGCIL"):

        super(Task, self).__init__(device, seed, cfg)
        self.cfg.runner_type = runner_type
        self.dataset = dataset
        self.cfg = cfg
        self.cfg.data_name = dataset.name
        self.cfg.input_dim = dataset.data.x.shape[-1]
        self.cfg.num_unseen_classes = dataset.num_unseen_classes
        self.cfg.num_total_classes = dataset.num_total_classes
        self.cfg.num_incremental_classes = dataset.num_incremental_classes
        self.cfg.num_base_classes = dataset.num_base_classes
        self.cfg.classes = dataset.classes
        self.cfg.trained_dir = self.trained_dir

        self.task_class_lists, self.train_data_masks, self.val_data_masks, self.test_data_masks, self.session_data_mask, self.incremental_known_data_masks, self.incremental_graph_masks = self.generate_incremental_data_mask()
        self.example_mask_dict = {}

    def generate_incremental_data_mask(self):

        assert ( self.cfg.num_total_classes  - self.cfg.num_base_classes - self.cfg.num_unseen_classes ) % self.cfg.num_incremental_classes == 0

        task_lists = [list(range(self.cfg.num_base_classes + self.cfg.num_unseen_classes))]
        for i in range(self.cfg.num_base_classes, self.cfg.num_total_classes, self.cfg.num_incremental_classes):
            if i + self.cfg.num_incremental_classes + self.cfg.num_unseen_classes > self.cfg.num_total_classes:
                break
            start_id = task_lists[-1][-self.cfg.num_unseen_classes]
            end_id = start_id + self.cfg.num_incremental_classes + self.cfg.num_unseen_classes
            task_lists.append(list(range(start_id, end_id)))

        task_lists = [[int(self.cfg.classes[task_id]) for task_id in tasks] for tasks in task_lists]
        print("Task lists are: ", task_lists)

        train_data_masks = []
        for l, task_list in enumerate(task_lists):
            # train masks
            train_data_mask = torch.zeros_like(self.dataset.data.y, dtype=torch.bool)
            for i in task_list[:-self.cfg.num_unseen_classes]:
                task_mask = torch.logical_and((self.dataset.data.y == i), self.dataset.data.train_mask)
                train_data_mask = torch.logical_or(train_data_mask, task_mask)

            train_data_masks.append(train_data_mask)

        print("# training samples and corresponding classes for each task: ", [(train_data_mask.sum().item(), task_lists[i][:-self.cfg.num_unseen_classes]) for i, train_data_mask in enumerate(train_data_masks)])

        val_data_masks = []
        for l, task_list in enumerate(task_lists):
            val_data_mask = torch.zeros_like(self.dataset.data.y, dtype=torch.bool)
            # valid masks
            for i in task_list[:-self.cfg.num_unseen_classes]:
                task_mask = torch.logical_and((self.dataset.data.y == i), self.dataset.data.val_mask)
                val_data_mask = torch.logical_or(val_data_mask, task_mask)
            val_data_masks.append(val_data_mask)

        print("# valid samples and corresponding classes for each task: ", [(val_data_mask.sum().item(), task_lists[i][:-self.cfg.num_unseen_classes]) for i, val_data_mask in enumerate(val_data_masks)])

        test_data_masks = []
        # for the test mask, we use all the previous classes for the testing purpose.
        test_data_mask = torch.zeros_like(self.dataset.data.y, dtype=torch.bool)
        # however, need to make sure the number of unseen classes is less than the number of incremental classes, otherwise need to change the logic.
        assert self.cfg.num_unseen_classes <= self.cfg.num_incremental_classes
        for l, task_list in enumerate(task_lists):
            # test masks
            for i in task_list:
                task_mask = torch.logical_and((self.dataset.data.y == i), self.dataset.data.test_mask)
                test_data_mask = torch.logical_or(test_data_mask, task_mask)
            test_data_masks.append(test_data_mask)

        print("# test samples and corresponding classes for each task: ", [(test_data_mask.sum().item(), task_lists[i]) for i, test_data_mask in enumerate(test_data_masks)])

        incremental_data_masks = []
        # for each of the later tasks, their graph size is incrementally increasing. (but during training we can only access the training data which only belong to specific tasks)
        incremental_graph_mask = torch.zeros_like(self.dataset.data.y, dtype=torch.bool)
        for l, task_list in enumerate(task_lists):
            # incremental masks
            for i in task_list:
                incremental_graph_mask = torch.logical_or(incremental_graph_mask, (self.dataset.data.y == i))

            incremental_data_masks.append(incremental_graph_mask)

        incremental_known_data_masks = []
        # for each of the later tasks, their graph size is incrementally increasing. (but during training we can only access the training data which only belong to specific tasks)
        incremental_known_graph_mask = torch.zeros_like(self.dataset.data.y, dtype=torch.bool)
        for l, task_list in enumerate(task_lists):
            # incremental masks
            for i in task_list[:-self.cfg.num_unseen_classes]:
                incremental_known_graph_mask = torch.logical_or(incremental_known_graph_mask, (self.dataset.data.y == i))

            incremental_known_data_masks.append(incremental_known_graph_mask)

        session_data_masks = []
        # for each of the later tasks, their graph size is incrementally increasing. (but during training we can only access the training data which only belong to specific tasks)
        for l, task_list in enumerate(task_lists):
            # incremental masks
            session_graph_mask = torch.zeros_like(self.dataset.data.y, dtype=torch.bool)
            for i in task_list[:-self.cfg.num_unseen_classes]:
                session_graph_mask = torch.logical_or(session_graph_mask, (self.dataset.data.y == i))

            session_data_masks.append(session_graph_mask)

        print("subgraph size and corresponding classes for each task: ", [(data_mask.sum().item(), self.dataset.data.y[data_mask].unique().numpy().tolist()) for i, data_mask in enumerate(incremental_data_masks)])

        return task_lists, train_data_masks, val_data_masks, test_data_masks, session_data_masks, incremental_known_data_masks, incremental_data_masks

    def get_known_classes(self, task_id):
        known_classes = [x for task_class in self.task_class_lists[:task_id + 1] for x in
                         task_class[:-self.cfg.num_unseen_classes]]
        return known_classes

    def run(self):

        self.initialize_models()

        overall_metrics = defaultdict(list)

        for t, (task_class_list, train_data_mask, val_data_mask, test_data_mask, session_data_mask, incremental_known_data_mask, incremental_data_mask) in enumerate(zip(self.task_class_lists, self.train_data_masks, self.val_data_masks, self.test_data_masks, self.session_data_mask, self.incremental_known_data_masks, self.incremental_graph_masks)):

            known_classes = self.get_known_classes(t)
            print("Task {}: training with known classes {}...".format(t+1, known_classes))

            known_sub_graph_data = self.get_sub_graph(self.dataset.data, incremental_known_data_mask)

            if t > 0:
                assert sorted(known_sub_graph_data.y[train_data_mask].unique().tolist()) == sorted(list(set(known_classes) - set(self.get_known_classes(t-1))))
            else:
                assert known_sub_graph_data.y[train_data_mask].unique().tolist() == known_classes

            overall_examplar_mask = torch.zeros_like(train_data_mask, dtype=torch.bool)
            if t > 0:
                # select examples from the last training set.
                prev_known_classes = self.get_known_classes(t-1)
                self.classifier = self.expand_classifier(len(prev_known_classes), len(known_classes))
                example_mask = self.get_examplar(known_sub_graph_data, self.train_data_masks[t-1], mode=self.cfg.examplar_type, distance=self.cfg.examplar.distance, budget=self.cfg.examplar.budget)
                self.example_mask_dict[t-1] = example_mask
                for _, example_mask in self.example_mask_dict.items():
                    overall_examplar_mask = torch.logical_or(overall_examplar_mask, example_mask)
                avg_num_samples_per_class = np.mean([((known_sub_graph_data.y == cls)&known_sub_graph_data.train_mask).sum() for cls in prev_known_classes])
                avg_num_examplar_per_class = np.mean([((known_sub_graph_data.y == cls)&overall_examplar_mask).sum() for cls in prev_known_classes])
                self.logger.info(f"# training samples per class: {avg_num_samples_per_class}, # examplars per class: {avg_num_examplar_per_class}")

            self.model.to(self.device)
            self.classifier.to(self.device)
            self.session_train(known_sub_graph_data, train_data_mask, val_data_mask, session_data_mask, self.example_mask_dict, t)
            save_model(model_dict={f"finetune_{self.cfg.data_name}_{self.cfg.runner_type}_{self.cfg.gnn_type}": self.model}, trained_dir=self.trained_dir)
            save_model(model_dict={f"finetune_{self.cfg.data_name}_{self.cfg.runner_type}_{self.cfg.gnn_type}_{self.cfg.classifier_type}": self.classifier}, trained_dir=self.trained_dir)

            full_sub_graph_data = self.get_sub_graph(self.dataset.data, incremental_data_mask)
            result_dict = self.session_test(full_sub_graph_data, train_data_mask, val_data_mask, test_data_mask, self.example_mask_dict, t)

            for key, value in result_dict.items():
                overall_metrics[key].append(value)
            print("Metrics for task {}: {}".format(t, result_dict))
            #
            # with torch.cuda.device(self.device):
            #     torch.cuda.empty_cache()

        # mean metric
        forgetting_acc = compute_average_forgetting(overall_metrics["class_accuracies"])
        overall_acc = compute_average_incremental_accuracy(overall_metrics["class_accuracies"])
        overall_oscr = np.mean(overall_metrics["oscr"])
        overall_aucroc = np.mean(overall_metrics["auc_roc"])
        overall_aucpr = np.mean(overall_metrics["auc_pr"])
        best_acc = np.mean(overall_metrics["best_acc"])

        print(f"forgetting_acc: {forgetting_acc}, best_acc: {best_acc}, overall_acc: {overall_acc}, overall_oscr: {overall_oscr}, overall_aucroc: {overall_aucroc}, overall_aucpr: {overall_aucpr}")
        return {"forgetting_acc": forgetting_acc, 'best_acc': best_acc, "overall_acc": overall_acc, "overall_oscr": overall_oscr, "overall_aucroc": overall_aucroc, "overall_aucpr": overall_aucpr}
        # overall_f1 = np.mean(overall_metrics["overall_f1"])
        # overall_acc = np.mean(overall_metrics["overall_accuracy"])
        # overall_ind_acc = np.mean(overall_metrics["ind_accuracy"])
        # overall_ood_acc = np.mean(overall_metrics["ood_accuracy"])

        #print(f"foregetting_acc: {forgetting_acc}, overall_f1: {overall_f1}, overall_acc: {overall_acc}, overall_ood_acc: {overall_ood_acc}, overall_ind_acc: {overall_ind_acc}")
        #print("Forgetting accuracy: {}, overall accuracy: {}, mean AUC ROC: {}, mean AUC PR: {}".format(forgetting_acc, overall_acc, mean_auc_roc, mean_auc_pr))
        #return {"forgeting": forgetting_acc, "f1": overall_f1, "acc": overall_acc, "iid_acc": overall_ind_acc, "ood_acc": overall_ood_acc}

    def get_one_session_metric(self, predicted, labels, ood_scores, task_id):
        known_classes = self.get_known_classes(task_id)
        openset_auc_pr = compute_auc_pr(labels, ood_scores, known_class_labels=known_classes)
        openset_auc_roc = compute_auc_roc(labels, ood_scores, known_class_labels=known_classes)
        accuracies = compute_class_accuracies(y_hat=predicted, y=labels, known_class_labels=known_classes)
        result_dict = {"auc_pr": openset_auc_pr, "auc_roc": openset_auc_roc, "accuracy": accuracies}
        return result_dict

    def update(self, task_id):
        pass

    def expand_classifier(self, num_prev_known_classes, num_current_known_classes, old_classifier=None):

        if self.cfg.classifier_type in ["prototype_ano", "prototype", "regular", "binary"]:
            if old_classifier is None:
                old_classifier = self.initialize_classifier(num_classes=num_prev_known_classes)
                model_dict = load_model(model_dict={f"finetune_{self.cfg.data_name}_{self.cfg.runner_type}_{self.cfg.gnn_type}_{self.cfg.classifier_type}": old_classifier}, trained_dir=self.cfg.trained_dir)
                old_classifier = model_dict[f"finetune_{self.cfg.data_name}_{self.cfg.runner_type}_{self.cfg.gnn_type}_{self.cfg.classifier_type}"]

            new_classifier = self.initialize_classifier(num_classes=num_current_known_classes)
            new_classifier.update_classifier(old_classifier)
            new_classifier.to(self.device)
            return new_classifier
        else:
            raise NotImplementedError

    def initialize_models(self):

        model = initialize_gnn_encoder(self.cfg)
        self.model = model

        self.classifier = self.initialize_classifier(num_classes=len(self.get_known_classes(task_id=0)))

    def get_examplar(self, sub_graph, train_mask, mode, distance, budget):

        example_mask = torch.zeros_like(train_mask, dtype=torch.bool)
        if mode=='random':
            train_indices = torch.where(train_mask)[0]

            labels = sub_graph.y[train_mask]
            unique_labels = labels.unique()

            for label in unique_labels:
                class_indices = train_indices[labels == label]

                sampled_indices = class_indices
                if len(class_indices) > budget:
                    sampled_indices = class_indices[torch.randperm(len(class_indices))[:budget]]

                example_mask[sampled_indices] = True

        elif mode is not None and 'CM' in mode:
            budget_dist_compute = 1000
            if mode == "CM":
                vecs = sub_graph.x
            else:
                embeds = self.model(sub_graph.x.to(self.device), sub_graph.edge_index.to(self.device))
                if self.cfg.classifier_type in ["prototype", "prototype_ano"]:
                    vecs = self.classifier.get_logit(embeds)
                else:
                    vecs = embeds

            node_ids_selected = []

            unique_labels = sub_graph.y[train_mask].unique()
            ids_per_cls_train = [np.where((sub_graph.y == i) & train_mask)[0] for i in unique_labels]
            example_mask = torch.zeros_like(train_mask, dtype=torch.bool)
            for i, id in enumerate(ids_per_cls_train):
                other_cls_ids = list(range(len(ids_per_cls_train)))
                other_cls_ids.pop(i)
                ids_selected0 = ids_per_cls_train[i] if len(
                    ids_per_cls_train[i]) < budget_dist_compute else random.choices(ids_per_cls_train[i],
                                                                                    k=budget_dist_compute)

                dist = []
                vecs_0 = vecs[ids_selected0]
                for j in other_cls_ids:
                    chosen_ids = random.choices(ids_per_cls_train[j],
                                                k=min(budget_dist_compute, len(ids_per_cls_train[j])))
                    vecs_1 = vecs[chosen_ids]
                    dist.append(torch.cdist(vecs_0, vecs_1))

                dist_ = torch.cat(dist, dim=-1)  # include distance to all the other classes
                n_selected = (dist_ < distance).sum(dim=-1)
                rank = n_selected.sort()[1].tolist()
                current_ids_selected = rank[:budget]
                node_ids_selected.extend([ids_per_cls_train[i][j] for j in current_ids_selected])

            example_mask[node_ids_selected] = True
        elif mode is not None and "MF" in mode:
            if mode == "MF":
                vecs = sub_graph.x
            else:
                embeds = self.model(sub_graph.x.to(self.device), sub_graph.edge_index.to(self.device))
                if self.cfg.classifier_type in ["prototype", "prototype_ano"]:
                    vecs = self.classifier.get_logit(embeds)
                else:
                    vecs = embeds

            unique_labels = sub_graph.y[train_mask].unique()
            ids_per_cls_train = [np.where((sub_graph.y == i) & train_mask)[0] for i in unique_labels]
            centers = [vecs[ids].mean(0) for ids in ids_per_cls_train]
            sim = [centers[i].view(1, -1).mm(vecs[ids_per_cls_train[i]].permute(1, 0)).squeeze() for i in
                   range(len(centers))]
            rank = [s.sort()[1].tolist() for s in sim]
            node_ids_selected = []
            for i, ids in enumerate(ids_per_cls_train):
                nearest = rank[i][0:min(budget, len(ids_per_cls_train[i]))]
                node_ids_selected.extend([ids[i] for i in nearest])
            example_mask[node_ids_selected] = True

        self.logger.info(f"selected {budget} random examples from each class using {mode}..In total {example_mask.sum()} examples.")

        return example_mask

    def session_train(self, train_graph, train_mask, valid_mask, session_mask, task_id):

        pass

    def session_test(self, model_list, sub_graph_data, test_data_mask, session_data_mask, task_id):
        pass

    def get_sub_graph(self, data, incremental_graph_mask):

        edge_index = data.edge_index
        mask = incremental_graph_mask[edge_index[0]] & incremental_graph_mask[edge_index[1]]

        # Filter the edges
        new_edge_index = edge_index[:, mask]

        sub_data = Data(x = data.x, edge_index=new_edge_index, y=data.y, edge_attr=torch.ones(size=(new_edge_index.shape[1],)), train_mask = data.train_mask)
        return sub_data

    def find_best_threshold(self, scores, labels, known_class, range=np.arange(0.05, 1.0, 0.02)):

        converted_labels = np.where(np.isin(labels, known_class), 1, 0)

        best_threshold = 0.0
        best_accuracy = 0.0

        # Iterate through thresholds from 0.05 to 0.95
        thresholds = range
        for threshold in thresholds:
            # Predict OOD labels based on the threshold
            predictions = (scores > threshold).astype(int)  # 1 for OOD, 0 for known

            # # Calculate OOD accuracy (how many predictions match the converted labels)
            accuracy = f1_score(converted_labels, predictions, average='macro')

            # Update the best threshold if this one is better
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_threshold = threshold

        return best_threshold

    def initialize_classifier(self, num_classes):
        if self.cfg.classifier_type == "prototype_ano":
            from classifiers.prototype_ano_classifier import PrototypeAnoClassifier
            classifier = PrototypeAnoClassifier(
                num_classes, self.cfg.backbone.hidden_dim,
                ae_type=self.cfg.ae_type, kl_loss_weight=self.cfg.vae.kl_loss_weight,
                reconst_weight=self.cfg.vae.reconst_weight,
                distance_metric=self.cfg.prototype_ano.distance_metric,
                use_regular_classifier=self.cfg.prototype_ano.use_regular_classifier,
                use_learnable_distance_scale=self.cfg.prototype_ano.use_learnable_distance_scale,
                negative_weight=self.cfg.prototype_ano.negative_weight)
        elif self.cfg.classifier_type == "prototype":
            from classifiers.prototype_classifier import PrototypeClassifier
            classifier = PrototypeClassifier(
                num_classes, self.cfg.backbone.hidden_dim,
                ae_type=self.cfg.ae_type, kl_loss_weight=self.cfg.vae.kl_loss_weight,
                reconst_weight=self.cfg.vae.reconst_weight,
                tau=self.cfg.prototype.temperature, distance_metric=self.cfg.prototype.distance_metric,
                use_regular_classifier=self.cfg.prototype.use_regular_classifier,
                use_learnable_distance_scale=self.cfg.prototype.use_learnable_distance_scale)
        else:
            raise NotImplementedError(f"Unknown classifier_type: {self.cfg.classifier_type}")
        return classifier


if __name__ == "__main__":

    from task_utils.tools import load_config
    config = load_config("/home/k/data/Projects/LLO/config/openset_lifelong/main.yml")

    from data_utils.load_arxiv import ArxivDataset
    dataset = ArxivDataset(config)

    Task(config).generate_incremental_data_mask(dataset)


