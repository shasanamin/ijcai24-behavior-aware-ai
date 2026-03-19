"""College Admission (CAd) experiments for Behavior-Aware AI.

Usage:
    python college_admission.py
    python college_admission.py --experiment weighting
    python college_admission.py --experiment expertise_overlap
    python college_admission.py --experiment confidence_calibration
    python college_admission.py --experiment threshold_variation
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

sys.path.insert(0, os.path.dirname(__file__))
from utils import (load_config, set_seeds, generate_cad_dataset,
                   simulate_human_binary, get_instance_weights,
                   get_threshold_distribution, compute_hai_accuracy,
                   PRIOR_PARAMS)

PROJECT_DIR = os.path.join(os.path.dirname(__file__))
RESULTS_DIR = os.path.join(PROJECT_DIR, 'results', 'college_admission')
SEEDS = [25, 303, 458, 712, 295]
PRIORS = ['uniform', 'unbalanced', 'u-shape', 'inv-u', 'delta']


def train_models(X_tr, y_tr, human_conf_tr, max_depth=5):
    """Train baseline and complementary RF models."""
    # Baseline
    m_base = RandomForestClassifier(max_depth=max_depth, n_jobs=-1)
    m_base.fit(X_tr, y_tr)

    # Complementary models for each weighting prior
    models = {'baseline': m_base}
    for prior in PRIORS:
        weights = get_instance_weights(human_conf_tr, prior=prior, num_classes=2,
                                       delta_loc=0.75)
        m_comp = RandomForestClassifier(max_depth=max_depth, n_jobs=-1)
        m_comp.fit(X_tr, y_tr, sample_weight=weights)
        models[prior] = m_comp

    return models


def run_weighting_experiment():
    """Figure 1: H-AI team accuracy across IW priors and threshold distributions."""
    print("Running weighting experiment (Figure 1)...")
    rows = []

    for seed_idx, seed in enumerate(SEEDS):
        set_seeds(seed)

        X, y, info = generate_cad_dataset()
        X_tr, X_te, y_tr, y_te, info_tr, info_te = train_test_split(
            X, y, info, test_size=0.2, random_state=seed)

        # Simulate human
        h_preds_tr, h_conf_tr = simulate_human_binary(
            X_tr, y_tr, info_tr, {0: 0.9, 1: 0.6}, conf_range=0.1)
        h_preds_te, h_conf_te = simulate_human_binary(
            X_te, y_te, info_te, {0: 0.9, 1: 0.6}, conf_range=0.1)

        # Train models
        models = train_models(X_tr, y_tr, h_conf_tr)

        # Evaluate for each threshold distribution
        for t_prior in PRIORS:
            t_dist = get_threshold_distribution(t_prior, num_classes=2, delta_loc=0.75)
            thresholds = t_dist.rvs(len(y_te))

            # Baseline H-AI
            base_preds = models['baseline'].predict(X_te)
            base_hai_acc = compute_hai_accuracy(y_te, h_preds_te, base_preds,
                                                 h_conf_te, thresholds)

            for iw_prior in PRIORS:
                comp_preds = models[iw_prior].predict(X_te)
                comp_hai_acc = compute_hai_accuracy(y_te, h_preds_te, comp_preds,
                                                     h_conf_te, thresholds)

                rows.append({
                    'seed': seed, 'seed_idx': seed_idx,
                    'threshold_dist': t_prior, 'iw_prior': iw_prior,
                    'human_acc': accuracy_score(y_te, h_preds_te),
                    'baseline_ai_acc': accuracy_score(y_te, base_preds),
                    'comp_ai_acc': accuracy_score(y_te, comp_preds),
                    'baseline_hai_acc': base_hai_acc,
                    'comp_hai_acc': comp_hai_acc,
                })

        print(f"  Seed {seed_idx+1}/{len(SEEDS)} done")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, 'weighting.csv'), index=False)
    print(f"  Saved weighting.csv ({len(df)} rows)")
    return df


def run_expertise_overlap_experiment():
    """Figure 2: Impact of human-AI expertise overlap."""
    print("Running expertise overlap experiment (Figure 2)...")
    rows = []

    # Overlap levels: accuracy pairs keeping overall ~0.825
    overlap_configs = {
        'v_high': {0: 0.95, 1: 0.45},
        'high':   {0: 0.90, 1: 0.60},
        'med':    {0: 0.80, 1: 0.80},
        'low':    {0: 0.65, 1: 0.80},
        'v_low':  {0: 0.55, 1: 0.90},
    }

    for seed_idx, seed in enumerate(SEEDS):
        set_seeds(seed)
        X, y, info = generate_cad_dataset()
        X_tr, X_te, y_tr, y_te, info_tr, info_te = train_test_split(
            X, y, info, test_size=0.2, random_state=seed)

        for overlap, acc_dict in overlap_configs.items():
            h_preds_tr, h_conf_tr = simulate_human_binary(
                X_tr, y_tr, info_tr, acc_dict, conf_range=0.1)
            h_preds_te, h_conf_te = simulate_human_binary(
                X_te, y_te, info_te, acc_dict, conf_range=0.1)

            # Baseline RF
            m_base = RandomForestClassifier(max_depth=5, n_jobs=-1)
            m_base.fit(X_tr, y_tr)
            base_preds = m_base.predict(X_te)

            # Complementary RF (heuristic: w_i = 1 - C_i, equivalent to uniform prior)
            weights = get_instance_weights(h_conf_tr, prior='uniform', num_classes=2)
            m_comp = RandomForestClassifier(max_depth=5, n_jobs=-1)
            m_comp.fit(X_tr, y_tr, sample_weight=weights)
            comp_preds = m_comp.predict(X_te)

            # Threshold: U[0.8, 0.9]
            thresholds = np.random.uniform(0.8, 0.9, len(y_te))

            rows.append({
                'seed': seed, 'seed_idx': seed_idx,
                'overlap': overlap,
                'acc_priv': acc_dict[0], 'acc_unpriv': acc_dict[1],
                'human_acc': accuracy_score(y_te, h_preds_te),
                'baseline_ai_acc': accuracy_score(y_te, base_preds),
                'comp_ai_acc': accuracy_score(y_te, comp_preds),
                'baseline_hai_acc': compute_hai_accuracy(
                    y_te, h_preds_te, base_preds, h_conf_te, thresholds),
                'comp_hai_acc': compute_hai_accuracy(
                    y_te, h_preds_te, comp_preds, h_conf_te, thresholds),
            })

        print(f"  Seed {seed_idx+1}/{len(SEEDS)} done")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, 'expertise_overlap.csv'), index=False)
    print(f"  Saved expertise_overlap.csv ({len(df)} rows)")
    return df


def run_confidence_calibration_experiment():
    """Figure 3: Impact of confidence calibration (lambda, omega)."""
    print("Running confidence calibration experiment (Figure 3)...")
    rows = []

    # (lambda, omega) pairs from the paper
    calib_configs = [
        (1.0, 1.0), (0.7, 1.0), (0.4, 1.0), (0.1, 1.0),
        (1.0, 0.7), (1.0, 0.4), (1.0, 0.1),
        (0.7, 0.7), (0.4, 0.4), (0.1, 0.1),
    ]

    for seed_idx, seed in enumerate(SEEDS):
        set_seeds(seed)
        X, y, info = generate_cad_dataset()
        X_tr, X_te, y_tr, y_te, info_tr, info_te = train_test_split(
            X, y, info, test_size=0.2, random_state=seed)

        for lam, omega in calib_configs:
            # Simulate human predictions (accuracy is fixed)
            acc_dict = {0: 0.9, 1: 0.6}
            n_tr = len(y_tr)
            n_te = len(y_te)
            min_conf, max_conf = 0.5, 1.0

            # Generate predictions
            h_preds_tr = np.zeros(n_tr, dtype=int)
            for i in range(n_tr):
                g = info_tr[i]
                h_preds_tr[i] = y_tr[i] if np.random.random() < acc_dict[g] else (1 - y_tr[i])

            h_preds_te = np.zeros(n_te, dtype=int)
            for i in range(n_te):
                g = info_te[i]
                h_preds_te[i] = y_te[i] if np.random.random() < acc_dict[g] else (1 - y_te[i])

            # Generate confidence with calibration
            # lambda: P(acc_hat_priv = acc_priv), else acc_hat_priv = 0.7
            # omega: P(acc_hat_unpriv = acc_unpriv), else acc_hat_unpriv = 0.8
            h_conf_tr = np.zeros(n_tr)
            h_conf_te = np.zeros(n_te)
            conf_range = 0.2

            for arr_info, arr_conf in [(info_tr, h_conf_tr), (info_te, h_conf_te)]:
                for i in range(len(arr_conf)):
                    g = arr_info[i]
                    if g == 0:  # privileged
                        acc_hat = 0.9 if np.random.random() < lam else 0.7
                    else:  # underprivileged
                        acc_hat = 0.6 if np.random.random() < omega else 0.8
                    low = max(acc_hat - conf_range, min_conf)
                    high = min(acc_hat + conf_range, max_conf)
                    arr_conf[i] = np.random.uniform(low, high)

            # Train models
            m_base = RandomForestClassifier(max_depth=5, n_jobs=-1)
            m_base.fit(X_tr, y_tr)
            base_preds = m_base.predict(X_te)

            # CBIW: confidence-based
            weights_cbiw = get_instance_weights(h_conf_tr, prior='uniform', num_classes=2)
            m_cbiw = RandomForestClassifier(max_depth=5, n_jobs=-1)
            m_cbiw.fit(X_tr, y_tr, sample_weight=weights_cbiw)
            cbiw_preds = m_cbiw.predict(X_te)

            # ABIW: accuracy-based (assumes perfect calibration)
            acc_weights = np.array([1 - acc_dict[info_tr[i]] for i in range(n_tr)])
            m_abiw = RandomForestClassifier(max_depth=5, n_jobs=-1)
            m_abiw.fit(X_tr, y_tr, sample_weight=acc_weights)
            abiw_preds = m_abiw.predict(X_te)

            thresholds = np.random.uniform(0.8, 0.9, n_te)

            rows.append({
                'seed': seed, 'seed_idx': seed_idx,
                'lambda': lam, 'omega': omega,
                'human_acc': accuracy_score(y_te, h_preds_te),
                'baseline_ai_acc': accuracy_score(y_te, base_preds),
                'cbiw_ai_acc': accuracy_score(y_te, cbiw_preds),
                'abiw_ai_acc': accuracy_score(y_te, abiw_preds),
                'baseline_hai_acc': compute_hai_accuracy(
                    y_te, h_preds_te, base_preds, h_conf_te, thresholds),
                'cbiw_hai_acc': compute_hai_accuracy(
                    y_te, h_preds_te, cbiw_preds, h_conf_te, thresholds),
                'abiw_hai_acc': compute_hai_accuracy(
                    y_te, h_preds_te, abiw_preds, h_conf_te, thresholds),
            })

        print(f"  Seed {seed_idx+1}/{len(SEEDS)} done")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, 'confidence_calibration.csv'), index=False)
    print(f"  Saved confidence_calibration.csv ({len(df)} rows)")
    return df


def run_threshold_variation_experiment():
    """Figure A3: Impact of average self-confidence threshold."""
    print("Running threshold variation experiment (Figure A3)...")
    rows = []

    # tau ~ U[tau_avg - 0.05, tau_avg + 0.05]
    thresh_configs = {
        'v_low':  (0.50, 0.60),
        'low':    (0.60, 0.70),
        'med':    (0.70, 0.80),
        'high':   (0.80, 0.90),
        'v_high': (0.90, 1.00),
    }

    for seed_idx, seed in enumerate(SEEDS):
        set_seeds(seed)
        X, y, info = generate_cad_dataset()
        X_tr, X_te, y_tr, y_te, info_tr, info_te = train_test_split(
            X, y, info, test_size=0.2, random_state=seed)

        h_preds_tr, h_conf_tr = simulate_human_binary(
            X_tr, y_tr, info_tr, {0: 0.9, 1: 0.6}, conf_range=0.1)
        h_preds_te, h_conf_te = simulate_human_binary(
            X_te, y_te, info_te, {0: 0.9, 1: 0.6}, conf_range=0.1)

        # Baseline
        m_base = RandomForestClassifier(max_depth=5, n_jobs=-1)
        m_base.fit(X_tr, y_tr)
        base_preds = m_base.predict(X_te)

        # Complementary (heuristic w_i = 1 - C_i)
        weights = get_instance_weights(h_conf_tr, prior='uniform', num_classes=2)
        m_comp = RandomForestClassifier(max_depth=5, n_jobs=-1)
        m_comp.fit(X_tr, y_tr, sample_weight=weights)
        comp_preds = m_comp.predict(X_te)

        for level, (t_lo, t_hi) in thresh_configs.items():
            thresholds = np.random.uniform(t_lo, t_hi, len(y_te))

            rows.append({
                'seed': seed, 'seed_idx': seed_idx,
                'threshold_level': level, 'tau_low': t_lo, 'tau_high': t_hi,
                'human_acc': accuracy_score(y_te, h_preds_te),
                'baseline_ai_acc': accuracy_score(y_te, base_preds),
                'comp_ai_acc': accuracy_score(y_te, comp_preds),
                'baseline_hai_acc': compute_hai_accuracy(
                    y_te, h_preds_te, base_preds, h_conf_te, thresholds),
                'comp_hai_acc': compute_hai_accuracy(
                    y_te, h_preds_te, comp_preds, h_conf_te, thresholds),
            })

        print(f"  Seed {seed_idx+1}/{len(SEEDS)} done")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, 'threshold_variation.csv'), index=False)
    print(f"  Saved threshold_variation.csv ({len(df)} rows)")
    return df


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='College Admission experiments')
    parser.add_argument('--experiment', type=str, default='all',
                        choices=['all', 'weighting', 'expertise_overlap',
                                 'confidence_calibration', 'threshold_variation'])
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    experiments = {
        'weighting': run_weighting_experiment,
        'expertise_overlap': run_expertise_overlap_experiment,
        'confidence_calibration': run_confidence_calibration_experiment,
        'threshold_variation': run_threshold_variation_experiment,
    }

    if args.experiment == 'all':
        for name, func in experiments.items():
            func()
    else:
        experiments[args.experiment]()

    print("\nAll done!")
