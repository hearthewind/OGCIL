import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np
import torch
from sklearn.metrics import f1_score


def find_threshold_by_entropy(logits, percent):
    logits = F.softmax(logits, dim=1)

    cat = Categorical(probs=logits)
    # compute entropy per sample
    entropy_per_sample = cat.entropy()
    # get the indices of the top 10% of samples with the highest entropy
    top_indices = entropy_per_sample.topk(int(percent * len(entropy_per_sample)))[1]
    # get the maximum class probabilities for the top 10% of samples
    max_class_probs = logits[top_indices].max(dim=1)[0]
    # calculate the average of the maximum class probabilities
    avg_E_unseen = max_class_probs.mean()

    avg_seen = np.mean(np.max(logits.cpu().detach().numpy(), axis=1))

    threshold = (avg_seen + avg_E_unseen) / 2
    return threshold


def find_threshold_by_gaussian(logits, labels, alpha, min_threshold):

    y = logits.detach().sigmoid()  # [num_examples, num_classes]

    # posterior "probabilities" p(y=l_i | x_j, y_j = li)
    uniq_labels = labels.unique()
    num_classes = len(uniq_labels)

    std_per_class = torch.zeros(num_classes, device=logits.device)

    for i in uniq_labels:
        # Filter for y_j == li
        y_i = y[labels == i, i]

        # for each existing point,
        # create a mirror point (not a probability),
        # mirrored on the mean of 1
        y_i_mirror = 1 + (1 - y_i)  # [num_examples, num_classes]

        # estimate the standard deviation per class
        # using both existing and the created points
        y_i_all = torch.cat([y_i, y_i_mirror], dim=0)
        # TODO: unbiased SD? orig work did not specify...
        std_i = y_i_all.std(dim=0, unbiased=True)  # scalar

        std_per_class[i] = std_i

    # Set the probability threshold t_i = max(0.5, 1 - alpha * SD_i)
    # Orig paper uses base threshold 0.5,
    # but we use a specified minimum threshold
    thresholds_per_class = (1 - alpha * std_per_class).clamp(min_threshold)
    thresholds_per_class = torch.where(thresholds_per_class > 0.5, 0.5, thresholds_per_class)

    return thresholds_per_class


def find_best_threshold(scores, labels, known_class, range=(0, 1), direction="pos"):

    converted_labels = np.where(np.isin(labels, known_class), 1, 0)

    best_threshold = 0.0
    best_accuracy = 0.0

    # Iterate through thresholds from 0.05 to 0.95
    thresholds = np.arange(range[0], range[1], 0.05)
    for threshold in thresholds:
        # Predict OOD labels based on the threshold
        if direction == "pos":
            predictions = (scores > threshold).astype(int)  # 1 for OOD, 0 for known
        else:
            predictions = (scores < threshold).astype(int)
        # # Calculate OOD accuracy (how many predictions match the converted labels)
        accuracy = f1_score(converted_labels, predictions, average='macro')

        # Update the best threshold if this one is better
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = threshold

    return best_threshold, best_accuracy