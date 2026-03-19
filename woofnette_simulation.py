"""WoofNette simulation experiments for Behavior-Aware AI.

Simulates human-AI team decision making on the WoofNette 10-class image
classification task. Trains baseline and complementary ResNet50 models,
then evaluates H-AI team accuracy under different conditions.

Results are saved as CSVs in results/woofnette/.

Usage:
    python woofnette_simulation.py
    python woofnette_simulation.py --target-acc 0.65
    python woofnette_simulation.py --seeds 0
"""

import os
import sys
import gc
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score
import scipy.stats as ss

sys.path.insert(0, os.path.dirname(__file__))
from utils import load_config, set_seeds, require_directory

PROJECT_DIR = os.path.join(os.path.dirname(__file__))
RESULTS_DIR = os.path.join(PROJECT_DIR, 'results', 'woofnette')


class AccuracyThresholdCallback(tf.keras.callbacks.Callback):
    """Stop training once target accuracy is reached."""

    def __init__(self, threshold=0.65):
        super().__init__()
        self.threshold = threshold

    def on_epoch_end(self, epoch, logs=None):
        acc = logs.get('accuracy', 0)
        if acc >= self.threshold:
            print(f"\n  Target accuracy {self.threshold:.0%} reached at epoch {epoch+1}")
            self.model.stop_training = True


def build_classifier(num_classes=10, input_shape=(128, 128, 3)):
    base = tf.keras.applications.ResNet50(
        weights='imagenet', include_top=False,
        input_shape=input_shape)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=input_shape),
        base,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Dense(num_classes * 4, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dense(num_classes, activation='softmax'),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.SGD(learning_rate=1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy'])

    return model


def simulate_human(y_true_onehot, group_info, acc_per_class, num_classes=10):
    n = y_true_onehot.shape[0]
    ohe_ixs = np.arange(num_classes)
    preds = np.zeros_like(y_true_onehot)

    for i in range(n):
        true_class = y_true_onehot[i].argmax()
        correct = np.random.choice(
            [False, True],
            p=[1 - acc_per_class[group_info[i]], acc_per_class[group_info[i]]])
        if correct:
            preds[i, true_class] = 1
        else:
            wrong_ix = np.random.choice(np.delete(ohe_ixs, true_class))
            preds[i, wrong_ix] = 1

    return preds


def set_max_to_one(a):
    """Convert soft predictions to hard one-hot (matching notebook)."""
    idx = a.argmax(axis=1)
    return (idx[:, None] == np.arange(a.shape[1])).astype(float)


def acc_ohe(Y, Y_pred):
    """Accuracy for one-hot encoded arrays (matching notebook)."""
    n = Y.shape[0]
    ohe_dim = Y.shape[1]
    return ((Y == Y_pred).sum(axis=1) == ohe_dim).sum() / n


def run_simulation(target_acc_filter=None, seed_indices=None):
    """Run the full WoofNette simulation (Figure A4).

    Args:
        target_acc_filter: If set, only run this specific target accuracy.
        seed_indices: If set, list of seed indices to run (0-indexed).
    """
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        tf.config.set_visible_devices(gpus[0], 'GPU')
        tf.config.experimental.set_memory_growth(gpus[0], True)
    tf.config.optimizer.set_jit(False)

    config = load_config()
    scratch_data_dir = require_directory(config['paths'].get('scratch_data'),
                                         'WoofNette scratch_data',
                                         base_dir=PROJECT_DIR)
    scratch_models_dir = require_directory(
        config['paths'].get('scratch_models') or config['paths'].get('scratch_data'),
        'WoofNette scratch_models',
        base_dir=PROJECT_DIR,
        create=True,
    )
    classes = config['classes']
    num_classes = len(classes)
    acc_per_class = [config['human_accuracy'][c] for c in classes]

    seeds = config['woofnette']['simulation']['seeds']
    if seed_indices is not None:
        seeds = [seeds[i] for i in seed_indices]

    # Load data (images stored as float32 in [0, 255] range)
    print("Loading WoofNette data...")
    X_train = np.load(os.path.join(scratch_data_dir, 'X_train.npy'))
    X_test = np.load(os.path.join(scratch_data_dir, 'X_test.npy'))
    Y_train_raw = np.load(os.path.join(scratch_data_dir, 'Y_train.npy'), allow_pickle=True)
    Y_test_raw = np.load(os.path.join(scratch_data_dir, 'Y_test.npy'), allow_pickle=True)
    print(f"  Train: {X_train.shape}, Test: {X_test.shape}")

    # NOTE: Intentionally skip normalization, which ResNet50 can handle internally.

    # Convert string labels to integer indices
    label_dict = {c: i for i, c in enumerate(classes)}
    if Y_train_raw.dtype.kind in ('U', 'S', 'O'):
        Y_train = np.array([label_dict[y] for y in Y_train_raw])
        Y_test = np.array([label_dict[y] for y in Y_test_raw])
    else:
        Y_train = Y_train_raw.astype(int)
        Y_test = Y_test_raw.astype(int)

    Y_train_ohe = tf.keras.utils.to_categorical(Y_train, num_classes)
    Y_test_ohe = tf.keras.utils.to_categorical(Y_test, num_classes)

    # Group info = class index (each class is its own group)
    ds_tr_info = Y_train.copy()
    ds_te_info = Y_test.copy()

    # Load agreement predictor for confidence estimates
    agr_model_path = os.path.join(scratch_models_dir, 'm_agr_resnet50.keras')
    print(f"  Loading agreement predictor from {os.path.basename(agr_model_path)}...")
    conf_model = tf.keras.models.load_model(agr_model_path)
    # Confidence is predicted on original 128x128 images (model has internal upsampling)
    print("  Computing predicted confidence...")
    h_conf_tr = conf_model.predict(X_train, batch_size=512).flatten()
    h_conf_te = conf_model.predict(X_test, batch_size=512).flatten()
    del conf_model
    gc.collect()
    tf.keras.backend.clear_session()

    # Target accuracies
    target_accs = config['woofnette']['simulation']['target_accuracies']
    if target_acc_filter is not None:
        target_accs = [target_acc_filter]

    # Threshold distributions (matching notebook exactly)
    # Uniform: Beta(1,1) on [1/K, 1] which is equivalent to U[1/K, 1]
    # Delta: tight uniform centered at 0.7 (approximating impulse)
    MIN_CONF = 1.0 / num_classes
    MAX_CONF = 1.0
    thresh_dists = {
        'uniform': ss.beta(a=1, b=1, loc=MIN_CONF, scale=MAX_CONF - MIN_CONF),
        'delta_0.7': ss.uniform(loc=0.699, scale=0.002),
    }

    # Instance weighting: w_i = 1 - C_hat_i (the heuristic weighting from the paper)
    iw = 1 - h_conf_tr

    max_epochs = 1000
    batch_size = 1024

    rows = []

    for seed_idx, seed in enumerate(seeds):
        print(f"\nSeed {seed_idx+1}/{len(seeds)} (seed={seed})")
        np.random.seed(seed)

        # Simulate human predictions (no confusion matrix, matching notebook cell 36)
        h_preds_tr = simulate_human(Y_train_ohe, ds_tr_info, acc_per_class, num_classes)
        h_preds_te = simulate_human(Y_test_ohe, ds_te_info, acc_per_class, num_classes)
        human_acc_te = acc_ohe(Y_test_ohe, h_preds_te) * 100
        print(f"  Human accuracy (test): {human_acc_te:.2f}%")

        for target_acc in target_accs:
            print(f"\n  Target AI accuracy: {target_acc}")

            # ---- Train baseline (regular) model ----
            tf.keras.backend.clear_session()
            set_seeds(seed)
            m_base = build_classifier(num_classes)
            m_base.fit(X_train, Y_train_ohe,
                       epochs=max_epochs, batch_size=batch_size,
                       validation_split=0.1, verbose=2,
                       callbacks=[AccuracyThresholdCallback(target_acc)])

            base_preds_te = set_max_to_one(m_base.predict(X_test))
            base_acc_te = acc_ohe(Y_test_ohe, base_preds_te) * 100
            print(f"    Baseline AI test acc: {base_acc_te:.2f}%")

            save_models = abs(target_acc - 0.65) < 0.01 and seed_idx == 0
            if save_models:
                m_base.save(os.path.join(scratch_models_dir, 'm_baseline_resnet50.keras'))
            del m_base
            gc.collect()

            # ---- Train complementary model ----
            print('\n    Training Complementary AI')
            tf.keras.backend.clear_session()
            set_seeds(seed)
            m_comp = build_classifier(num_classes)
            m_comp.fit(X_train, Y_train_ohe,
                       epochs=max_epochs, batch_size=batch_size,
                       validation_split=0.1, verbose=2,
                       sample_weight=iw,
                       callbacks=[AccuracyThresholdCallback(target_acc)])

            comp_preds_te = set_max_to_one(m_comp.predict(X_test))
            comp_acc_te = acc_ohe(Y_test_ohe, comp_preds_te) * 100
            print(f"    Complementary AI test acc: {comp_acc_te:.2f}%")

            if save_models:
                m_comp.save(os.path.join(scratch_models_dir, 'm_complementary_resnet50.keras'))
                print("    Saved baseline and complementary models")
            del m_comp
            gc.collect()

            # ---- H-AI Team evaluation ----
            # Convert to integer predictions for team computation
            y_te = Y_test_ohe.argmax(axis=1)
            y_p_te_h = h_preds_te.argmax(axis=1)
            y_p_te_r = base_preds_te.argmax(axis=1)
            y_p_te_c = comp_preds_te.argmax(axis=1)

            for t_name, t_dist in thresh_dists.items():
                thresh_te = t_dist.rvs(len(y_te))

                # H-AI team with baseline AI
                low_conf_mask = h_conf_te < thresh_te
                y_p_te_fin_r = y_p_te_h.copy()
                y_p_te_fin_r[low_conf_mask] = y_p_te_r[low_conf_mask]
                hai_base = accuracy_score(y_te, y_p_te_fin_r) * 100

                # H-AI team with complementary AI
                y_p_te_fin_c = y_p_te_h.copy()
                y_p_te_fin_c[low_conf_mask] = y_p_te_c[low_conf_mask]
                hai_comp = accuracy_score(y_te, y_p_te_fin_c) * 100

                rows.append({
                    'seed': seed, 'seed_idx': seed_idx,
                    'target_acc': target_acc,
                    'threshold_dist': t_name,
                    'human_acc': human_acc_te,
                    'baseline_ai_acc': base_acc_te,
                    'comp_ai_acc': comp_acc_te,
                    'baseline_hai_acc': hai_base,
                    'comp_hai_acc': hai_comp,
                })

            print(f"    H-AI (uniform): base={rows[-2]['baseline_hai_acc']:.2f}%, "
                  f"comp={rows[-2]['comp_hai_acc']:.2f}%")
            print(f"    H-AI (delta):   base={rows[-1]['baseline_hai_acc']:.2f}%, "
                  f"comp={rows[-1]['comp_hai_acc']:.2f}%")

    df = pd.DataFrame(rows)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, 'simulation.csv')
    df.to_csv(out_path, index=False)
    print(f"\nSaved {out_path} ({len(df)} rows)")
    return df


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='WoofNette simulation')
    parser.add_argument('--target-acc', type=float, default=None,
                        help='Run for a single target accuracy')
    parser.add_argument('--seeds', type=int, nargs='+', default=None,
                        help='Seed indices to run (0-indexed), e.g. --seeds 0')
    args = parser.parse_args()

    run_simulation(
        target_acc_filter=args.target_acc,
        seed_indices=args.seeds,
    )
