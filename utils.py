"""Shared utilities for Behavior-Aware AI experiments."""

import os
import numpy as np
import scipy.stats as ss
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from sklearn.metrics import accuracy_score
import yaml


def load_config(config_path=None):
    if config_path is None:
        config_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
    with open(config_path) as f:
        return yaml.safe_load(f)


def get_project_dir():
    return os.path.dirname(__file__)


def resolve_optional_path(path_value, base_dir=None):
    if not path_value:
        return None
    if os.path.isabs(path_value):
        return path_value
    root = base_dir if base_dir is not None else get_project_dir()
    return os.path.join(root, path_value)


def require_directory(path_value, description, base_dir=None, create=False):
    path = resolve_optional_path(path_value, base_dir=base_dir)
    if path is None:
        raise ValueError(
            f"Missing configuration for {description}. Please set the corresponding path in config.yaml."
        )
    if create:
        os.makedirs(path, exist_ok=True)
    elif not os.path.isdir(path):
        raise FileNotFoundError(
            f"{description} directory not found: {path}. Update config.yaml to point to a valid directory."
        )
    return path


def set_seeds(seed):
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# College Admission Dataset Generation
# ---------------------------------------------------------------------------

def _range_scale(x, low, high):
    """Linearly scale x values to [low, high] range."""
    return low + (high - low) * (x - x.min()) / (x.max() - x.min())


def _flip(X, y, prob_min, prob_max, flip_negs_only=True):
    """Flip labels based on feature-dependent probabilities."""
    N = len(y)
    rands = np.random.rand(N)
    X_rs = _range_scale(X, prob_min, prob_max)

    for i in range(N):
        p = X_rs[i]
        if y[i]:
            p = prob_max - p
        if rands[i] <= p:
            if flip_negs_only:
                if not y[i]:
                    y[i] = True
            else:
                y[i] = not y[i]
    return y


def generate_cad_dataset(n_instances=100000, minority_prop=0.25, threshold=0.5,
                         prob_min=0.5, prob_max=1.0, flip_qmax=0.1):
    """Generate the College Admission synthetic dataset.

    Returns X (n, 2), y (n,), group_info (n,) where:
    - Features: [test_score, gpa]
    - group 0 = privileged (majority), group 1 = underprivileged (minority)
    - SCORE more predictive for privileged, GPA more predictive for underprivileged.
    """
    n1 = int(minority_prop * n_instances)
    n0 = n_instances - n1

    # Privileged group: SCORE (X[:,0]) is primary predictor
    X0 = np.random.uniform(size=(n0, 2))
    y0 = ((X0[:, 0] > threshold) &
          _flip(X0[:, 0] + X0[:, 1], X0[:, 1] > threshold, prob_min, prob_max)).astype(int)

    # Underprivileged group: GPA (X[:,1]) is primary predictor
    X1 = np.random.uniform(size=(n1, 2))
    y1 = (_flip(X1[:, 0] + X1[:, 1], X1[:, 0] > threshold, prob_min, prob_max) &
          (X1[:, 1] > threshold)).astype(int)

    X = np.concatenate([X0, X1])
    y = np.concatenate([y0, y1])
    info = np.concatenate([np.zeros(n0, dtype=int), np.ones(n1, dtype=int)])

    # Random noise flips (proportional to feature sum)
    y = _flip(X[:, 0] + X[:, 1], y.astype(bool), 0, flip_qmax, flip_negs_only=False).astype(int)

    return shuffle(X, y, info)


# ---------------------------------------------------------------------------
# Synthetic Human Simulation
# ---------------------------------------------------------------------------

def simulate_human_binary(X, y, group_info, acc_per_group, conf_range=0.1):
    """Simulate a binary-task human decision maker.

    Args:
        X, y: features and labels
        group_info: group assignment per instance
        acc_per_group: dict mapping group_id -> accuracy
        conf_range: confidence sampled from [acc_g - conf_range, acc_g + conf_range]

    Returns: (predictions, confidences)
    """
    n = len(y)
    min_conf, max_conf = 0.5, 1.0  # binary classification

    preds = np.zeros(n, dtype=int)
    for i in range(n):
        g = group_info[i]
        correct = np.random.random() < acc_per_group[g]
        preds[i] = y[i] if correct else (1 - y[i])

    confs = np.zeros(n)
    for g in np.unique(group_info):
        mask = group_info == g
        low = max(acc_per_group[g] - conf_range, min_conf)
        high = min(acc_per_group[g] + conf_range, max_conf)
        confs[mask] = np.random.uniform(low, high, mask.sum())

    return preds, confs


def simulate_human_multiclass(y_true, group_info, acc_per_group, num_classes,
                              confusion_matrix=None, conf_range=0.05):
    """Simulate a multiclass human decision maker.

    Args:
        y_true: one-hot encoded true labels (n, num_classes)
        group_info: class assignment per instance
        acc_per_group: list of accuracy per class
        num_classes: number of classes
        confusion_matrix: optional normalized confusion matrix for realistic errors
        conf_range: confidence variation range

    Returns: (predictions_onehot, confidences)
    """
    n = y_true.shape[0]
    preds = np.zeros_like(y_true)

    for i in range(n):
        true_class = y_true[i].argmax()
        g = group_info[i]
        correct = np.random.random() < acc_per_group[g]

        if correct:
            pred_class = true_class
        else:
            if confusion_matrix is not None:
                # Use confusion matrix for realistic error patterns
                probs = confusion_matrix[true_class].copy()
                probs[true_class] = 0
                probs = probs / probs.sum()
                pred_class = np.random.choice(num_classes, p=probs)
            else:
                others = [c for c in range(num_classes) if c != true_class]
                pred_class = np.random.choice(others)
        preds[i, pred_class] = 1

    return preds


# ---------------------------------------------------------------------------
# Instance Weighting
# ---------------------------------------------------------------------------

# Beta distribution parameters for threshold/weighting priors
PRIOR_PARAMS = {
    'uniform':     {'a': 1,   'b': 1},
    'unbalanced':  {'a': 1,   'b': 2},
    'u-shape':     {'a': 0.5, 'b': 0.5},
    'inv-u':       {'a': 2,   'b': 2},
}


def get_instance_weights(confidences, prior='uniform', num_classes=2, delta_loc=None):
    """Compute instance weights using Beta CDF-based weighting.

    w_i = 1 - F_T(C_i), where F_T is the CDF of the threshold distribution.

    Args:
        confidences: array of human confidence values
        prior: one of 'uniform', 'unbalanced', 'u-shape', 'inv-u', 'delta'
        num_classes: for setting confidence range [1/K, 1]
        delta_loc: location for delta prior (required if prior='delta')

    Returns: array of instance weights
    """
    min_conf = 1.0 / num_classes
    scale = 1.0 - min_conf

    if prior == 'delta':
        loc = delta_loc if delta_loc is not None else 0.75
        return 1 - ss.uniform(loc=loc - 0.001, scale=0.002).cdf(confidences)
    else:
        params = PRIOR_PARAMS[prior]
        return 1 - ss.beta(a=params['a'], b=params['b'], loc=min_conf, scale=scale).cdf(confidences)


def get_threshold_distribution(prior='uniform', num_classes=2, delta_loc=None):
    """Get a scipy distribution object for sampling thresholds.

    Returns a scipy.stats distribution that can be used with .rvs() to sample.
    """
    min_conf = 1.0 / num_classes
    scale = 1.0 - min_conf

    if prior == 'delta':
        loc = delta_loc if delta_loc is not None else 0.75
        return ss.uniform(loc=loc - 0.001, scale=0.002)
    else:
        params = PRIOR_PARAMS[prior]
        return ss.beta(a=params['a'], b=params['b'], loc=min_conf, scale=scale)


# ---------------------------------------------------------------------------
# Human-AI Team Evaluation
# ---------------------------------------------------------------------------

def compute_hai_team_predictions(human_preds, ai_preds, human_conf, thresholds):
    """Compute H-AI team predictions using threshold-based model.

    Human keeps own prediction if confidence > threshold, else adopts AI.
    """
    team_preds = human_preds.copy()
    defer_mask = human_conf < thresholds
    team_preds[defer_mask] = ai_preds[defer_mask]
    return team_preds


def compute_hai_accuracy(y_true, human_preds, ai_preds, human_conf, thresholds):
    """Compute H-AI team accuracy under threshold-based model."""
    team_preds = compute_hai_team_predictions(human_preds, ai_preds, human_conf, thresholds)
    return accuracy_score(y_true, team_preds)
