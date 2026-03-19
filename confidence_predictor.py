"""Train confidence and agreement predictors for WoofNette images.

Uses ResNet50 to predict:
  1. Human self-confidence (average confidence per image)
  2. Inter-annotator agreement (proportion matching majority vote)

These predictors are used in the complementary AI training pipeline.

Usage:
    python confidence_predictor.py
    python confidence_predictor.py --model confidence
    python confidence_predictor.py --model agreement
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from scipy.stats import pearsonr

sys.path.insert(0, os.path.dirname(__file__))
from utils import load_config, set_seeds, require_directory

PROJECT_DIR = os.path.join(os.path.dirname(__file__))
SEED = 42


def load_pilot_data():
    """Load pilot study data and compute per-image statistics."""
    df = pd.read_csv(os.path.join(PROJECT_DIR, 'data', 'pilot_study.csv'))
    df = df[df['imageName'] != 'attention.png'].copy()

    config = load_config()
    classes = config['classes']

    results = []
    for img_name, grp in df.groupby('imageName'):
        true_class = img_name.split('_')[0]
        preds = grp['prediction'].values
        confs = grp['confidence'].values / 100.0  # normalize to [0, 1]

        # Majority vote
        majority = pd.Series(preds).mode().iloc[0]
        agreement = (preds == majority).mean()
        accuracy = (preds == classes.index(true_class)).mean()
        avg_conf = confs.mean()

        results.append({
            'imageName': img_name,
            'true_class': true_class,
            'accuracy': accuracy,
            'agreement': agreement,
            'confidence': avg_conf,
        })

    return pd.DataFrame(results)


def load_images(image_names, image_dir, target_size=(128, 128)):
    """Load and preprocess images."""
    images = []
    for name in image_names:
        path = os.path.join(image_dir, name)
        img = load_img(path, target_size=target_size)
        img_array = img_to_array(img) / 255.0
        images.append(img_array)
    return np.array(images)


def build_model(input_shape=(128, 128, 3)):
    """Build ResNet50-based regression model."""
    base = tf.keras.applications.ResNet50(
        weights='imagenet', include_top=False,
        input_shape=(224, 224, input_shape[2]))

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=input_shape),
        tf.keras.layers.Resizing(224, 224, interpolation='bilinear'),
        base,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Dense(10, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dense(1, activation='sigmoid'),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.SGD(),
        loss='mean_squared_error',
        metrics=[tf.keras.metrics.RootMeanSquaredError(),
                 'mean_absolute_error'])

    return model


def train_predictor(X_tr, y_tr, X_te, y_te, model_name, save_path, epochs=500):
    """Train and evaluate a predictor model."""
    print(f"\n{'='*60}")
    print(f"Training {model_name} predictor")
    print(f"{'='*60}")
    print(f"Train: {len(X_tr)} images, Test: {len(X_te)} images")

    # Baseline (mean prediction)
    baseline_rmse_tr = np.sqrt(np.mean((y_tr - y_tr.mean())**2))
    baseline_rmse_te = np.sqrt(np.mean((y_te - y_tr.mean())**2))
    print(f"Baseline (mean) RMSE: train={baseline_rmse_tr:.4f}, test={baseline_rmse_te:.4f}")

    model = build_model()
    model.fit(X_tr, y_tr, epochs=epochs, verbose=2)

    # Evaluate
    y_pred_tr = model.predict(X_tr).flatten()
    y_pred_te = model.predict(X_te).flatten()

    rmse_tr = np.sqrt(np.mean((y_tr - y_pred_tr)**2))
    rmse_te = np.sqrt(np.mean((y_te - y_pred_te)**2))
    r_tr, _ = pearsonr(y_tr, y_pred_tr)
    r_te, _ = pearsonr(y_te, y_pred_te)

    print(f"\nResults:")
    print(f"  Train - RMSE: {rmse_tr:.4f}, Pearson R: {r_tr:.3f}")
    print(f"  Test  - RMSE: {rmse_te:.4f}, Pearson R: {r_te:.3f}")

    model.save(save_path)
    print(f"Model saved to: {save_path}")

    return model


def main():
    parser = argparse.ArgumentParser(description='Train confidence/agreement predictors')
    parser.add_argument('--model', type=str, default='both',
                        choices=['both', 'confidence', 'agreement'])
    parser.add_argument('--epochs', type=int, default=500)
    args = parser.parse_args()

    set_seeds(SEED)
    config = load_config()
    scratch_models_dir = require_directory(
        config['paths'].get('scratch_models') or config['paths'].get('scratch_data'),
        'WoofNette scratch_models',
        base_dir=PROJECT_DIR,
        create=True,
    )
    image_dir = os.path.join(PROJECT_DIR, 'data', 'pilot_images')

    # Load pilot data statistics
    print("Loading pilot study data...")
    df_img = load_pilot_data()
    print(f"  {len(df_img)} images with annotations")

    # Train/test split (90/10)
    np.random.seed(SEED)
    test_idx = np.random.choice(len(df_img), int(0.1 * len(df_img)), replace=False)
    train_idx = np.array([i for i in range(len(df_img)) if i not in test_idx])

    print(f"  Train: {len(train_idx)}, Test: {len(test_idx)}")

    # Load images
    print("Loading images...")
    all_images = load_images(df_img['imageName'].values, image_dir)
    X_tr, X_te = all_images[train_idx], all_images[test_idx]

    if args.model in ('both', 'confidence'):
        y_conf_tr = df_img['confidence'].values[train_idx]
        y_conf_te = df_img['confidence'].values[test_idx]
        train_predictor(X_tr, y_conf_tr, X_te, y_conf_te,
                        'confidence',
                        os.path.join(scratch_models_dir, 'm_conf_resnet50.keras'),
                        epochs=args.epochs)

    if args.model in ('both', 'agreement'):
        y_agr_tr = df_img['agreement'].values[train_idx]
        y_agr_te = df_img['agreement'].values[test_idx]
        train_predictor(X_tr, y_agr_tr, X_te, y_agr_te,
                        'agreement',
                        os.path.join(scratch_models_dir, 'm_agr_resnet50.keras'),
                        epochs=args.epochs)


if __name__ == '__main__':
    main()
