import logging
import copy
import random

import numpy as np
import torch
from tqdm import tqdm

from task_utils.evaluation import (
    compute_class_accuracies,
    calculate_aucroc_aucpr,
    calculate_oscr,
    calculate_overall_acc_by_best_threshold,
)
from task_utils.base_task import Task as BaseTask


class Task(BaseTask):

    def __init__(self, cfg, dataset, seed=None, device=None, runner_type="OGCIL"):
        super(Task, self).__init__(cfg, dataset, seed, device, runner_type)
        self.logger = logging.getLogger(type(self).__name__)

        self.pseudo_iid_embeddings = torch.empty(size=(0, self.cfg.backbone.hidden_dim)).to(self.device)
        self.pseudo_iid_labels = torch.empty(size=(0,)).to(self.device).type(torch.long)
        self.pseudo_iid_valid_embeddings = torch.empty(size=(0, self.cfg.backbone.hidden_dim)).to(self.device)
        self.pseudo_iid_valid_labels = torch.empty(size=(0,)).to(self.device).type(torch.long)

        self.pseudo_ood_embeddings = torch.empty(size=(0, self.cfg.backbone.hidden_dim)).to(self.device)
        self.pseudo_ood_labels = torch.empty(size=(0,)).to(self.device).type(torch.long)

    def session_test(self, test_graph, train_mask, valid_mask, test_mask, examplar_mask_dict, task_id):
        test_graph = test_graph.to(self.device)
        known_classes = self.get_known_classes(task_id)

        examplar_mask = torch.zeros_like(train_mask)
        for _, example_mask in examplar_mask_dict.items():
            examplar_mask = torch.logical_or(examplar_mask, example_mask)

        if self.cfg.autocast:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                predicted, scores, labels = self.get_test_results(
                    test_graph, train_mask, valid_mask, test_mask, examplar_mask, known_classes)
        else:
            predicted, scores, labels = self.get_test_results(
                test_graph, train_mask, valid_mask, test_mask, examplar_mask, known_classes)

        known_class_acc = compute_class_accuracies(predicted, labels, known_classes)
        overall_acc = calculate_overall_acc_by_best_threshold(scores, predicted, labels, known_classes)
        auc_roc, auc_pr = calculate_aucroc_aucpr(scores, labels, known_classes)
        oscr = calculate_oscr(scores, predicted, labels, known_classes)
        return {
            "class_accuracies": known_class_acc,
            "best_acc": overall_acc,
            "auc_roc": auc_roc,
            "auc_pr": auc_pr,
            "oscr": oscr,
        }

    def session_train(self, train_graph, train_mask, valid_mask, session_mask, examplar_mask_dict, task_id):
        known_classes = self.get_known_classes(task_id)

        parameter_list = list(self.classifier.parameters())
        if "finetune_base" in self.cfg.train_mode:
            parameter_list.extend(list(self.model.parameters()))

        optimizer = torch.optim.Adam(parameter_list, lr=self.cfg.lr)
        scaler = torch.cuda.amp.GradScaler() if self.cfg.autocast else None

        pbar = tqdm(range(self.cfg.epochs), ncols=250)
        best_accuracies = -1
        best_accuracies_dict = None
        best_model_state, best_classifier_state = None, None
        best_epoch = 0

        train_graph = train_graph.to(self.device)
        train_mask = train_mask.to(self.device)
        valid_mask = valid_mask.to(self.device)
        session_mask = session_mask.to(self.device)

        examplar_mask_dict = {k: v.to(self.device) for k, v in examplar_mask_dict.items()}
        examplar_mask = torch.zeros_like(train_mask).to(self.device)
        for _, example_mask in examplar_mask_dict.items():
            examplar_mask = torch.logical_or(examplar_mask, example_mask)

        if self.cfg.autocast:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                self.init_train(task_id, train_graph, examplar_mask_dict)
        else:
            self.init_train(task_id, train_graph, examplar_mask_dict)

        cnt = 0
        for epoch in pbar:
            optimizer.zero_grad()
            if self.cfg.autocast:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    train_loss, loss_dict = self.train_epoch(
                        train_graph, train_mask, valid_mask, session_mask, examplar_mask, task_id)
            else:
                train_loss, loss_dict = self.train_epoch(
                    train_graph, train_mask, valid_mask, session_mask, examplar_mask, task_id)

            if self.cfg.autocast:
                scaler.scale(train_loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                train_loss.backward()
                optimizer.step()

            if self.cfg.autocast:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    if epoch % 50 == 0:
                        self.update_ood_pseudo_samples(train_graph, train_mask, examplar_mask, task_id)
                    predicted, target_labels = self.get_valid_results(train_graph, valid_mask)
            else:
                if epoch % 50 == 0:
                    self.update_ood_pseudo_samples(train_graph, train_mask, examplar_mask, task_id)
                predicted, target_labels = self.get_valid_results(train_graph, valid_mask)

            accuracies = compute_class_accuracies(
                y_hat=predicted, y=target_labels, known_class_labels=known_classes)

            if self.cfg.valid_mode == "best_valid_results":
                if best_accuracies < np.mean([v for k, v in accuracies.items()]):
                    cnt = 0
                    best_accuracies = np.mean([v for k, v in accuracies.items()])
                    best_accuracies_dict = accuracies
                    best_model_state = copy.deepcopy(self.model.state_dict())
                    best_classifier_state = copy.deepcopy(self.classifier.state_dict())
                    best_epoch = epoch
                else:
                    cnt += 1
                    if cnt > self.cfg.patience:
                        self.logger.info("Early stopping at epoch {}".format(best_epoch))
                        break
            else:
                best_model_state = copy.deepcopy(self.model.state_dict())
                best_classifier_state = copy.deepcopy(self.classifier.state_dict())
                best_epoch = epoch
                best_accuracies = np.mean([v for k, v in accuracies.items()])
                best_accuracies_dict = accuracies

            pbar.set_postfix(
                epoch=f"{(epoch + 1)}/{self.cfg.epochs}",
                loss_dict={k: round(v, 2) for k, v in loss_dict.items()},
                overall_acc=round(best_accuracies, 2),
                valid_acc={k: round(v, 2) for k, v in best_accuracies_dict.items()},
                best_epoch=best_epoch,
            )

        self.model.load_state_dict(best_model_state)
        self.classifier.load_state_dict(best_classifier_state)

        if self.cfg.autocast:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                self.end_train(train_graph, train_mask, task_id)
        else:
            self.end_train(train_graph, train_mask, task_id)

    def init_train(self, task_id, train_graph, examplar_mask_dict):
        if task_id > 0 and self.cfg.use_kd:
            node_embeddings = self.model(train_graph.x, train_graph.edge_index)
            self.node_embeddings_for_prev_model = node_embeddings.detach()

    def end_train(self, train_graph, train_mask, task_id):
        if self.cfg.use_iid_pseudo_samples:
            self.update_iid_pseudo_samples(task_id)

    @torch.no_grad()
    def update_iid_pseudo_samples(self, task_id):
        self.pseudo_iid_embeddings, self.pseudo_iid_labels = self.generate_pseudo_iid_samples(
            num_samples_per_class=self.cfg.pseudo_iid.num_samples, task_id=task_id)
        self.pseudo_iid_valid_embeddings, self.pseudo_iid_valid_labels = self.generate_pseudo_iid_samples(
            num_samples_per_class=self.cfg.pseudo_iid.num_samples, task_id=task_id)

    @torch.no_grad()
    def update_ood_pseudo_samples(self, train_graph, train_mask, examplar_mask, task_id):
        if self.cfg.use_ood_pseudo_samples:
            node_embeds = self.model(train_graph.x, train_graph.edge_index, edge_attr=train_graph.edge_attr)
            pseudo_iid_embeddings = node_embeds[torch.logical_or(train_mask, examplar_mask)]
            pseudo_iid_labels = train_graph.y[torch.logical_or(train_mask, examplar_mask)]
            if len(self.pseudo_iid_labels) > 0:
                pseudo_iid_embeddings = torch.cat([self.pseudo_iid_embeddings, pseudo_iid_embeddings], dim=0)
                pseudo_iid_labels = torch.cat([self.pseudo_iid_labels, pseudo_iid_labels], dim=0)
            pseudo_ood_embeddings, pseudo_ood_labels = self.generate_ood_pseudo_samples(
                pseudo_iid_embeddings, pseudo_iid_labels,
                self.cfg.pseudo_ood.num_samples,
                alpha=self.cfg.pseudo_ood.alpha, beta=self.cfg.pseudo_ood.beta)
            self.pseudo_ood_embeddings = pseudo_ood_embeddings
            self.pseudo_ood_labels = pseudo_ood_labels

    def train_epoch(self, train_graph, train_mask, valid_mask, session_mask, examplar_mask, task_id):
        self.model.train()
        self.classifier.train()

        train_loss = 0
        loss_dict = {}

        node_embeds = self.model(train_graph.x, train_graph.edge_index)

        if self.cfg.use_kd and task_id > 0:
            old_output_embeds = self.node_embeddings_for_prev_model
            t_kd_loss = self.cfg.kd_loss.current_task_weight * torch.nn.MSELoss()(
                old_output_embeds.detach()[train_mask], node_embeds[train_mask])
            if examplar_mask.sum() > 0:
                t_kd_loss += self.cfg.kd_loss.prev_task_weight * torch.nn.MSELoss()(
                    old_output_embeds.detach()[examplar_mask], node_embeds[examplar_mask])
            train_loss += t_kd_loss
            loss_dict["kd"] = t_kd_loss.item()

        node_embeds_train = node_embeds[train_mask]
        node_labels_train = train_graph.y[train_mask]

        if self.cfg.use_iid_pseudo_samples and task_id > 0 and len(self.pseudo_iid_embeddings) > 0:
            sup_iid_pseudo_train_loss = self.classifier.get_loss(
                self.pseudo_iid_embeddings, labels=self.pseudo_iid_labels)
            loss_dict["pseudo_iid"] = sup_iid_pseudo_train_loss.item()
            train_loss += self.cfg.pseudo_iid.weight * sup_iid_pseudo_train_loss

        if self.cfg.use_ood_pseudo_samples and len(self.pseudo_ood_embeddings) > 0:
            sup_ood_pseudo_train_loss = self.classifier.get_loss(
                self.pseudo_ood_embeddings, labels=self.pseudo_ood_labels)
            loss_dict["pseudo_ood"] = sup_ood_pseudo_train_loss.item()
            train_loss += self.cfg.pseudo_ood.weight * sup_ood_pseudo_train_loss

        sup_train_loss = self.classifier.get_loss(node_embeds_train, labels=node_labels_train)

        if self.cfg.examplar_type is not None and examplar_mask.sum() > 0 and task_id > 0:
            buffer_size = examplar_mask.sum()
            beta = buffer_size / (buffer_size + len(node_embeds_train))
            examplar_train_loss = self.classifier.get_loss(
                node_embeds[examplar_mask], labels=train_graph.y[examplar_mask])
            train_loss += beta * sup_train_loss + (1 - beta) * examplar_train_loss
            loss_dict.update({"examplar_sup": (1 - beta.item()) * examplar_train_loss.item()})
            loss_dict["sup"] = beta.item() * sup_train_loss.item()
        else:
            train_loss += sup_train_loss
            loss_dict["sup"] = sup_train_loss.item()

        if self.cfg.ae_type is not None:
            node_embeds_to_reconstruct = torch.cat(
                [node_embeds_train, node_embeds[examplar_mask], self.pseudo_iid_embeddings], axis=0)
            node_labels_to_reconstruct = torch.cat(
                [node_labels_train, train_graph.y[examplar_mask], self.pseudo_iid_labels], axis=0)
            reconst_loss = self.classifier.get_reconstuction_loss(
                node_embeds_to_reconstruct, node_labels_to_reconstruct)
            train_loss += reconst_loss
            loss_dict["reconst"] = reconst_loss.item()

        return train_loss, loss_dict

    @torch.no_grad()
    def get_valid_results(self, valid_graph, val_mask):
        self.model.eval()
        self.classifier.eval()
        out = self.model(valid_graph.x, valid_graph.edge_index)
        predicted = self.classifier.predict(out[val_mask]).cpu().numpy()
        target_labels = valid_graph.y[val_mask].cpu().numpy()
        return predicted, target_labels

    def get_test_results(self, subgraph, train_mask, valid_mask, test_mask, examplar_mask, known_classes):
        self.model.eval()
        self.classifier.eval()

        outputs = self.model(subgraph.x, subgraph.edge_index)
        scores = self.classifier.cal_ood_score(
            outputs, edge_index=subgraph.edge_index, agg_type="max")[test_mask].detach().cpu().numpy()
        close_set_predicted = self.classifier.predict(outputs[test_mask]).cpu().numpy()

        labels = subgraph.y[test_mask].cpu().numpy()
        labels = np.where(np.isin(labels, known_classes), labels, len(known_classes))
        return close_set_predicted, scores, labels

    @torch.no_grad()
    def generate_pseudo_iid_samples(self, num_samples_per_class, task_id):
        self.classifier.eval()

        pseudo_samples = []
        pseudo_labels = []

        known_classes = self.get_known_classes(task_id)
        num_classes = len(known_classes)

        for cls in range(num_classes):
            y = torch.tensor([cls] * num_samples_per_class).to(self.device)
            mu_y = self.classifier.get_prototypes()[y]

            if self.cfg.ae_type == "AE":
                std = self.classifier.vae.class_latent_std[y]
                z = mu_y + std * torch.randn_like(mu_y)
            elif self.cfg.ae_type == "class_conditional_VAE":
                z = mu_y + torch.randn_like(mu_y)

            samples = self.classifier.vae.decode(z)
            pseudo_samples.append(samples)
            pseudo_labels.append(y)

        pseudo_samples = torch.cat(pseudo_samples, dim=0).to(self.device)
        pseudo_labels = torch.cat(pseudo_labels, dim=0).to(self.device).type(torch.long)
        return pseudo_samples, pseudo_labels

    @torch.no_grad()
    def generate_ood_pseudo_samples(self, pseudo_samples, pseudo_labels, num_ood_samples, alpha=2.0, beta=2.0):
        num_classes = pseudo_labels.max().item() + 1

        class_to_indices = {}
        for cls in range(num_classes):
            indices = (pseudo_labels == cls).nonzero(as_tuple=True)[0]
            class_to_indices[cls] = indices

        pseudo_ood_samples = []
        pseudo_ood_labels = []

        num_generated = 0
        while num_generated < num_ood_samples:
            classes = random.sample(range(num_classes), 2)
            cls1, cls2 = classes[0], classes[1]

            if len(class_to_indices[cls1]) == 0 or len(class_to_indices[cls2]) == 0:
                continue

            idx1 = random.choice(class_to_indices[cls1]).item()
            idx2 = random.choice(class_to_indices[cls2]).item()

            sample1 = pseudo_samples[idx1]
            sample2 = pseudo_samples[idx2]
            lam = torch.distributions.Beta(alpha, beta).sample().item()
            mixed_sample = lam * sample1 + (1 - lam) * sample2

            pseudo_ood_samples.append(mixed_sample.unsqueeze(0))
            pseudo_ood_labels.append(torch.tensor(num_classes, device=self.device))
            num_generated += 1

        pseudo_ood_samples = torch.cat(pseudo_ood_samples, dim=0)
        pseudo_ood_labels = torch.stack(pseudo_ood_labels)
        return pseudo_ood_samples, pseudo_ood_labels
