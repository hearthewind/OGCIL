from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, precision_recall_curve, auc
from collections import defaultdict
import numpy as np
from sklearn.metrics import f1_score


def compute_class_accuracies(y_hat, y, known_class_labels):

    # Filter out the unknown classes
    known_mask = np.isin(y, known_class_labels)
    y_hat_known = y_hat[known_mask]
    y_known = y[known_mask]

    # Get the unique class labels, excluding the unknown classes
    classes = np.unique(y_known)

    # Initialize a dictionary to store accuracies for each class
    class_accuracies = {}

    # Compute accuracy for each known class
    for cls in classes:
        # Get the indices where the true label is the current class
        cls_mask = (y_known == cls)

        # Compute the number of correct predictions for the current class
        correct_predictions = np.sum(y_hat_known[cls_mask] == y_known[cls_mask])

        # Compute the total number of instances for the current class
        total_instances = np.sum(cls_mask)

        # Calculate accuracy for the current class
        if total_instances > 0:
            accuracy = correct_predictions / total_instances
        else:
            accuracy = 0.0

        # Store the accuracy in the dictionary
        class_accuracies[int(cls)] = float(accuracy)

    return class_accuracies


# def compute_average_forgetting(accuracies):
#
#     num_tasks = len(accuracies)
#     forgetting_per_task = []
#
#     # Calculate forgetting for each task except the last one
#     for i in range(num_tasks - 1):
#         # Maximum accuracy achieved on task i before learning any subsequent tasks
#         max_accuracy_before = max(accuracies[i][0:i + 1])
#
#         # Accuracy on task i after learning all subsequent tasks
#         final_accuracy = accuracies[i][-1]
#
#         # Forgetting for task i is the difference between max accuracy and final accuracy
#         forgetting = max_accuracy_before - final_accuracy
#         forgetting_per_task.append(forgetting)
#
#     # Compute the average forgetting across all tasks (excluding the last one)
#     average_forgetting = sum(forgetting_per_task) / (num_tasks - 1)
#     return average_forgetting


def compute_average_forgetting(accuracies):

    num_tasks = len(accuracies)
    forgetting_per_class = defaultdict(list)

    # Calculate forgetting for each class across all tasks except the last one
    for i in range(1, num_tasks):
        current_task_accuracies = accuracies[i]

        for cls, accuracy in current_task_accuracies.items():
            # Initialize forgetting for this class if not already done
            if cls not in forgetting_per_class:
                forgetting_per_class[cls] = []

            # Find the maximum accuracy before learning any subsequent tasks
            max_accuracy_before = max(acc[cls] for acc in accuracies[0:i + 1] if cls in acc)

            # Accuracy on this class after learning all subsequent tasks
            final_accuracy = accuracies[i].get(cls, 0)

            # Calculate forgetting for this class and task
            forgetting = max_accuracy_before - final_accuracy
            forgetting_per_class[cls].append(forgetting)

    # Compute the average forgetting across all classes
    average_forgetting_per_class = [sum(forgettings) / len(forgettings) for forgettings in forgetting_per_class.values()]
    average_forgetting = sum(average_forgetting_per_class) / len(average_forgetting_per_class) if average_forgetting_per_class else 0.0

    return average_forgetting


def compute_average_incremental_accuracy(accuracies):
    """
    Compute the average incremental accuracy across all tasks.

    Args:
        accuracies (list of dicts): A list where each element is a dictionary
                                    containing class-wise accuracies for a given task.

    Returns:
        float: The average incremental accuracy.
    """
    num_tasks = len(accuracies)
    total_accuracy = 0
    count = 0

    # Loop over each task
    for i in range(num_tasks):
        # Sum the accuracies for each class in this task's dictionary
        total_accuracy += sum(accuracies[i].values())
        # Count the number of class accuracy measurements for this task
        count += len(accuracies[i])

    # Compute the average incremental accuracy
    average_incremental_accuracy = total_accuracy / count if count > 0 else 0.0

    return average_incremental_accuracy


def compute_auc_roc(y_true, y_scores, known_class_labels):

    # Create a binary label for known vs unknown classes
    binary_labels = np.isin(y_true, known_class_labels).astype(int)  # 1 if known class, 0 if unknown

    # Compute the AUROC score using sklearn's roc_auc_score
    auc_roc = roc_auc_score(binary_labels, y_scores)

    return float(auc_roc)


def compute_auc_pr(y_true, y_scores, known_class_labels):

    # Create a binary label for known vs unknown classes
    binary_labels = np.isin(y_true, known_class_labels).astype(int)  # 1 if known class, 0 if unknown

    # Compute the AUROC score using sklearn's roc_auc_score
    auc_pr = average_precision_score(binary_labels, y_scores)

    return float(auc_pr)


def compute_ind_ood_accuracies(predicted, labels, known_classes):

    known_mask = np.isin(labels, known_classes)
    unknown_mask = np.logical_not(known_mask)

    ind_acc = accuracy_score(predicted[known_mask], labels[known_mask])
    ood_acc = accuracy_score(predicted[unknown_mask], labels[unknown_mask])
    return ind_acc, ood_acc


def calculate_oscr(scores, predicted_classes, labels, known_classes):

    # Identify known and unknown samples
    known_mask = np.isin(labels, known_classes)
    unknown_mask = ~known_mask

    # Initialize thresholds for evaluation
    #thresholds = np.linspace(0, 1, 100)  # 100 thresholds from 0 to 1
    thresholds = np.linspace(scores.min(), scores.max(), 100)  # Adjust to distance range

    ccr_list = []  # Correct Classification Rate
    fpr_list = []  # False Positive Rate

    for threshold in thresholds:
        # CCR: Proportion of correctly classified known samples above the threshold
        correct_known = (labels[known_mask] == predicted_classes[known_mask]) & (scores[known_mask] >= threshold)
        ccr = np.sum(correct_known) / np.sum(known_mask)

        # FPR: Proportion of unknown samples classified as known above the threshold
        false_unknown = scores[unknown_mask] >= threshold
        fpr = np.sum(false_unknown) / np.sum(unknown_mask)

        ccr_list.append(ccr)
        fpr_list.append(fpr)

    # Calculate the area under the CCR-FPR curve
    ccr_array = np.array(ccr_list)
    fpr_array = np.array(fpr_list)

    sorted_indices = np.argsort(fpr_array)
    fpr_array = fpr_array[sorted_indices]
    ccr_array = ccr_array[sorted_indices]

    oscr = np.trapezoid(ccr_array, fpr_array)

    return oscr


def calculate_aucroc_aucpr(scores, labels, known_classes):
    """
    Calculate AUROC and AUCPR for open-set recognition.

    Parameters:
        scores (np.ndarray): Array of shape (n_samples, n_classes) with predicted scores.
        labels (np.ndarray): Array of shape (n_samples,) with ground-truth labels.
        known_classes (np.ndarray): Array of known class indices.

    Returns:
        auroc (float): Area Under the ROC Curve.
        aucpr (float): Area Under the Precision-Recall Curve.
    """
    # Identify known and unknown samples
    is_known = np.isin(labels, known_classes).astype(int)

    auroc = roc_auc_score(is_known, scores)

    # Precision-Recall curve
    precision, recall, _ = precision_recall_curve(is_known, scores)
    aucpr = auc(recall, precision)

    return auroc, aucpr


def calculate_overall_acc_by_best_threshold(scores, predicted_class, labels, known_classes):

    converted_labels = np.where(np.isin(labels, known_classes), 1, 0)

    best_threshold = 0.0
    best_accuracy = 0.0

    # Iterate through thresholds from 0.05 to 0.95
    thresholds = np.linspace(scores.min(), scores.max(), 100)  # Adjust to distance range
    for threshold in thresholds:
        # Predict OOD labels based on the threshold
        predictions = (scores > threshold).astype(int)  # 1 for OOD, 0 for known
        # # Calculate OOD accuracy (how many predictions match the converted labels)
        accuracy = f1_score(converted_labels, predictions, average='macro')

        # Update the best threshold if this one is better
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = threshold

    predicted = np.where(scores > best_threshold, predicted_class, len(known_classes))
    labels = np.where(np.isin(labels, known_classes), labels, len(known_classes))
    overall_acc = accuracy_score(predicted, labels)

    return overall_acc