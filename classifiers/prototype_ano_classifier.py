import torch
import torch.nn.functional as F
from classifiers.class_conditional_vae import ClassConditionalVAE
from classifiers.class_ae import ClassAE


class PrototypeAnoClassifier(torch.nn.Module):

    def __init__(self, num_class, hidden_dim, ae_type, kl_loss_weight, reconst_weight, use_learnable_distance_scale, negative_weight, use_regular_classifier=False, distance_metric="euclidean"):
        super(PrototypeAnoClassifier, self).__init__()
        self.num_class = num_class
        self.distance_metric = distance_metric
        self.ae_type = ae_type
        self.use_regular_classifier = use_regular_classifier
        self.use_learnable_distance_scale = use_learnable_distance_scale
        self.negative_weight = negative_weight

        self.learnable_prototypes = torch.nn.Parameter(torch.empty(num_class, hidden_dim // 2))
        torch.nn.init.kaiming_uniform_(self.learnable_prototypes, nonlinearity='leaky_relu', mode='fan_in', a=0.01)

        if self.ae_type == "class_conditional_VAE":
            self.vae = ClassConditionalVAE(hidden_dim, hidden_dim, num_class, reconst_weight, kl_loss_weight)
        elif self.ae_type == "AE":
            self.vae = ClassAE(hidden_dim, hidden_dim, num_class, reconst_weight=reconst_weight)
        else:
            self.answer_lr = torch.nn.Sequential(torch.nn.Linear(hidden_dim, hidden_dim // 2), torch.nn.ReLU(), torch.nn.Linear(hidden_dim // 2, hidden_dim // 2))

        self.ood_classifier = None

        if self.use_regular_classifier:
            self.answer_lr_regular = torch.nn.Sequential(torch.nn.Linear(hidden_dim, hidden_dim // 2), torch.nn.ReLU(), torch.nn.Linear(hidden_dim // 2, num_class))

        if self.use_learnable_distance_scale:
            self.distance_scale = torch.nn.Parameter(torch.Tensor(1))
            torch.nn.init.constant_(self.distance_scale, 1.0)
        else:
            distance_scale = torch.Tensor(1)
            torch.nn.init.constant_(distance_scale, 1.0)
            self.register_buffer("distance_scale", distance_scale)

    def get_loss(self, node_embeddings, labels):

        distances = self.get_logit(node_embeddings)

        # Create one-hot encoding for labels
        num_prototypes = self.get_prototypes().size(0)
        one_hot_labels = F.one_hot(labels, num_classes=num_prototypes+1)  # Shape: (num_nodes, num_prototypes)

        # Positive term: Only for nodes belonging to their respective class
        positive_term = (distances * one_hot_labels[:, :num_prototypes]).sum(dim=1)  # Shape: (num_nodes,)

        # Negative term: For nodes not belonging to their respective class
        negative_mask = 1 - one_hot_labels[:, :num_prototypes]  # Mask for nodes NOT in their respective class
        negative_term = torch.log(1 - torch.exp(-distances) + 1e-8)  # Avoid log(0)
        negative_term = self.negative_weight * (negative_term * negative_mask).sum(dim=1)  # Shape: (num_nodes,)

        # Combine positive and negative terms
        loss = (positive_term - negative_term).mean()  # Shape: (num_nodes,)

        if self.use_regular_classifier:
            known_label_mask = labels < self.num_class
            if known_label_mask.sum() > 0:
                loss += self.get_ce_loss(node_embeddings[known_label_mask], labels[known_label_mask])

        return loss

    def get_ce_loss(self, node_embeddings, labels):
        ce_loss = F.cross_entropy(self.answer_lr_regular(node_embeddings), labels)
        return ce_loss

    def get_reconstuction_loss(self, node_embeddings, labels):
        if self.ae_type == "class_conditional_VAE":
            return self.vae.get_loss(node_embeddings, labels, prototypes=self.get_prototypes())
        elif self.ae_type == "AE":
            reconst_loss = self.vae.get_loss(node_embeddings, labels)
            return reconst_loss

    def get_prototypes(self):

        return self.learnable_prototypes

    def get_logit(self, node_embeddings):

        node_embeddings = self.get_out_embeddings(node_embeddings)

        # Compute pairwise distances or similarities
        if self.distance_metric == 'euclidean':
            distances = torch.abs(self.distance_scale) * torch.cdist(node_embeddings, self.get_prototypes(), p=2) ** 2  # Squared Euclidean distance
        elif self.distance_metric == "euclidean_norm":
            distances = torch.abs(self.distance_scale) * torch.cdist(F.normalize(node_embeddings), F.normalize(self.get_prototypes()), p=2, compute_mode="donot_use_mm_for_euclid_dist") ** 2  # Squared Euclidean distance
        elif self.distance_metric == 'manhattan':
            distances = torch.abs(self.distance_scale) * torch.cdist(node_embeddings, self.get_prototypes(), p=1)  # Manhattan distance
        elif self.distance_metric == 'cosine':
            distances = 1 - torch.abs(self.distance_scale) * F.cosine_similarity(node_embeddings.unsqueeze(1), self.get_prototypes().unsqueeze(0), dim=-1)
        else:
            raise ValueError(f"Unsupported distance metric: {self.distance_metric}")

        return distances

    def get_out_embeddings(self, node_embeddings):
        if self.ae_type == "class_conditional_VAE":
            # if self.distance_metric == "euclidean_norm":
            #     node_embeddings, _ = self.vae.encode(node_embeddings, norm=True)
            # else:
            node_embeddings, _ = self.vae.encode(node_embeddings)
        elif self.ae_type == "AE":
            node_embeddings = self.vae.encode(node_embeddings)
        else:
            node_embeddings = self.answer_lr(node_embeddings)
        return node_embeddings

    def predict(self, node_embeddings):

        if self.use_regular_classifier:
            logits = self.answer_lr_regular(node_embeddings)
            predicted_labels = logits.argmax(dim=1)  # Closest prototype has the smallest distance
        else:
            distances = self.get_logit(node_embeddings)
            predicted_labels = distances.argmin(dim=1)
        return predicted_labels

    # def predict_by_ce(self, node_embeddings):
    #     logits = self.answer_lr_regular(node_embeddings)
    #     predicted_labels = logits.argmax(dim=1)  # Closest prototype has the smallest distance
    #     return predicted_labels

    def update_classifier(self, old_classifier):
        # Get the number of prototypes in the old classifier
        num_old_prototypes = old_classifier.learnable_prototypes.size(0)
        num_new_prototypes = self.learnable_prototypes.size(0)

        # Ensure the new classifier has at least as many prototypes as the old classifier
        if num_new_prototypes < num_old_prototypes:
            raise ValueError("The new classifier must have at least as many prototypes as the old classifier.")

        # Update the prototypes in the new classifier with the parameters from the old classifier
        with torch.no_grad():
            self.learnable_prototypes[:num_old_prototypes] = old_classifier.learnable_prototypes

        # Update the VAE component if it exists
        if self.ae_type is not None:
            self.vae.update(old_classifier.vae)
        else:
            self.answer_lr.load_state_dict(old_classifier.answer_lr.state_dict())

        if self.use_regular_classifier:
            # Extract the existing weights and biases from the old layer
            old_fc2 = old_classifier.answer_lr_regular[-1]  # The last Linear layer
            old_num_classes = old_fc2.out_features
            new_num_classes = self.answer_lr_regular[-1].out_features

            # Create new weights for the final layer
            new_weights = torch.zeros(new_num_classes, old_fc2.in_features)  # Shape [new_num_classes, hidden_dim // 2]
            new_bias = torch.zeros(new_num_classes)  # Shape [new_num_classes]

            # Copy old weights and biases
            new_weights[:old_num_classes] = old_fc2.weight.data
            new_bias[:old_num_classes] = old_fc2.bias.data

            # Initialize the weights and biases for new classes
            torch.nn.init.kaiming_normal_(new_weights[old_num_classes:], nonlinearity='linear')  # Initialize new weights
            torch.nn.init.constant_(new_bias[old_num_classes:], 0.0)  # Initialize new biases

            # Replace the final Linear layer with the updated weights and biases
            self.answer_lr_regular[-1] = torch.nn.Linear(old_fc2.in_features, new_num_classes)
            self.answer_lr_regular[-1].weight.data = new_weights
            self.answer_lr_regular[-1].bias.data = new_bias

            self.answer_lr_regular[0].load_state_dict(self.answer_lr_regular[0].state_dict())

        if self.use_learnable_distance_scale:
            self.distance_scale.data = old_classifier.distance_scale

    def cal_ood_score(self, node_embeddings, edge_index=None, agg_type="max"):
        distances = self.get_logit(node_embeddings)

        # Compute pairwise distances or similarities
        if self.distance_metric == 'euclidean':
            #scores = F.softmax(-distances, dim=1)  # Squared Euclidean distance
            scores = -distances#torch.exp(-distances)  # Squared Euclidean distance
        elif self.distance_metric == 'euclidean_norm':
            scores = -distances#torch.exp(-distances)  # Squared Euclidean distance
        elif self.distance_metric == 'manhattan':
            scores = F.softmax(-distances, dim=1)
        elif self.distance_metric == 'cosine':
            scores = F.softmax(1-distances, dim=1)  # Softmax over similarities
        else:
            raise ValueError(f"Unsupported distance metric: {self.distance_metric}")

        if agg_type == "min":
            score, _ = torch.min(scores, dim=1)
        else:
            score, _ = torch.max(scores, dim=1)
        return score

    # def predict_open_set(self, node_embeddings, threshold, edge_index=None, agg_type="min"):
    #
    #     score = self.cal_ood_score(node_embeddings, edge_index, agg_type=agg_type)
    #
    #     if self.use_regular_classifier:
    #         predicted = self.predict_by_ce(node_embeddings)
    #     else:
    #         predicted = self.predict(node_embeddings)
    #
    #     if agg_type in ["min", 'max']:
    #         predicted = torch.where(score < threshold, predicted, self.num_class)
    #     else:
    #         predicted = torch.where(torch.any(score < threshold), predicted, self.num_class)
    #
    #     return predicted


    # def predict_open_set(self, node_embeddings, edge_index=None):
    #
    #     distances = self.get_logit(node_embeddings)
    #
    #     # Compute pairwise distances or similarities
    #     if self.distance_metric == 'euclidean':
    #         #scores = F.softmax(-distances, dim=1)  # Squared Euclidean distance
    #         scores = torch.exp(-distances)  # Squared Euclidean distance
    #     elif self.distance_metric == 'euclidean_norm':
    #         scores = torch.exp(-distances)  # Squared Euclidean distance
    #     elif self.distance_metric == 'manhattan':
    #         scores = F.softmax(-distances, dim=1)
    #     elif self.distance_metric == 'cosine':
    #         scores = F.softmax(1-distances, dim=1)  # Softmax over similarities
    #     else:
    #         raise ValueError(f"Unsupported distance metric: {self.distance_metric}")
    #
    #     if self.ood_classifier is not None:
    #         score = self.ood_classifier.get_ood_scores(scores)
    #     elif self.ood_type == "entropy":
    #         probs = F.softmax(scores, dim=1)
    #         probs = torch.clamp(probs, 1e-7, 1.0)
    #         score = 1+(probs * torch.log(probs)).mean(dim=1).detach().cpu().numpy()
    #     else:
    #         score, _ = torch.max(scores, dim = 1)
    #
    #     if self.ood_node_aggregation:
    #         assert edge_index is not None
    #         score = self.ood_score_aggregation(score, edge_index)
    #
    #     return score





