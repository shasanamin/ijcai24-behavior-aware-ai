import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import seaborn as sns
from scipy.stats import f_oneway
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from utils import load_config, generate_cad_dataset, resolve_optional_path

# Paper plotting style
rcParams_paper = {
    'figure.dpi': 200.0,
    'xtick.bottom': True,
    'ytick.left': False,
    'legend.loc': 'upper left',
    'legend.fancybox': True,
    'axes.edgecolor': 'grey',
    'axes.xmargin': 0.05,
    'text.usetex': False,
}
sns.set_theme(style='ticks', rc=rcParams_paper)

# Font sizes matching paper
FONTSIZE_LABELS = 22
FONTSIZE_TICKS = 18
FONTSIZE_TITLE = 24

# Colors matching paper
COLOR_BASELINE = 'lightcoral'
COLOR_COMPLEMENTARY = 'mediumseagreen'
COLOR_HUMAN = 'gray'

# Paths
DATA_DIR = 'data'
RESULTS_DIR = 'results'
FIGURES_DIR = os.path.join(RESULTS_DIR, 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

# Load config
config = load_config('config.yaml')
CLASSES = config['classes']
OBJECTS = config['objects']
DOGS = config['dogs']

# Class ordering for plots (dogs first, then objects - matching paper)
DISPLAY_ORDER_DOGS = ['Australian terrier', 'Border terrier', 'Dingo',
                      'Old English sheepdog', 'Rhodesian ridgeback']
DISPLAY_ORDER_OBJECTS = ['church', 'garbage truck', 'gas pump', 'golf ball', 'parachute']
DISPLAY_ORDER = DISPLAY_ORDER_DOGS + DISPLAY_ORDER_OBJECTS

SHORT_NAMES = {
    'Australian terrier': 'Australian\nTerrier',
    'Border terrier': 'Border\nTerrier',
    'Dingo': 'Dingo',
    'Old English sheepdog': 'Old English\nSheepdog',
    'Rhodesian ridgeback': 'Rhodesian\nRidgeback',
    'church': 'Church',
    'garbage truck': 'Garbage\nTruck',
    'gas pump': 'Gas Pump',
    'golf ball': 'Golf Ball',
    'parachute': 'Parachute',
}


def _load_results_csv(*path_parts):
    csv_path = os.path.join(RESULTS_DIR, *path_parts)
    if not os.path.exists(csv_path):
        print(f"  Skipping: missing results file {csv_path}")
        return None
    return pd.read_csv(csv_path)


def figure_A1_cad_samples():
    """Figure A1: College Admission Dataset Visualization"""
    print("Generating Figure A1: College Admission Dataset...")

    np.random.seed(25)
    X, y, info = generate_cad_dataset(n_instances=100000)

    # Subsample for visualization - use only 100 points for clear paper-style visualization
    # Sample proportionally from each group
    n_sample = 100
    idx_priv = np.where(info == 0)[0]
    idx_unpriv = np.where(info == 1)[0]
    n_priv = int(n_sample * 0.75)  # Match minority_prop=0.25
    n_unpriv = n_sample - n_priv
    sampled_idx = np.concatenate([
        np.random.choice(idx_priv, n_priv, replace=False),
        np.random.choice(idx_unpriv, n_unpriv, replace=False)
    ])
    Xs, ys, infos = X[sampled_idx], y[sampled_idx], info[sampled_idx]

    fig, ax = plt.subplots(figsize=(9, 9))

    masks = {
        ('Privileged', 'Admit'):     (infos == 0) & (ys == 1),
        ('Privileged', 'Reject'):    (infos == 0) & (ys == 0),
        ('Underprivileged', 'Admit'): (infos == 1) & (ys == 1),
        ('Underprivileged', 'Reject'): (infos == 1) & (ys == 0),
    }
    colors = {'Privileged': 'forestgreen', 'Underprivileged': 'crimson'}
    markers = {'Admit': '+', 'Reject': '_'}

    # Use larger markers (s=200) and thicker lines for visibility
    for (grp, outcome), mask in masks.items():
        ax.scatter(Xs[mask, 0], Xs[mask, 1], c=colors[grp], marker=markers[outcome],
                  alpha=0.9, s=200, linewidths=3)

    ax.set_xlabel('Test Score', fontsize=FONTSIZE_LABELS)
    ax.set_ylabel('GPA', fontsize=FONTSIZE_LABELS)
    ax.tick_params(axis='both', labelsize=FONTSIZE_TICKS)

    # Dual legend matching paper style (outside figure on right)
    g_plain = mlines.Line2D([], [], color='forestgreen')
    r_plain = mlines.Line2D([], [], color='crimson')
    k_plus = mlines.Line2D([], [], color='k', marker='+', linewidth=0, markersize=10)
    k_minus = mlines.Line2D([], [], color='k', marker='_', linewidth=0, markersize=10)

    legend_admit = ax.legend(
        handles=[k_plus, k_minus], labels=['Admitted', 'Rejected'],
        title='Outcome', title_fontsize=10, fontsize=8, bbox_to_anchor=(1, 0.92)
    )
    ax.add_artist(legend_admit)
    ax.legend(
        handles=[g_plain, r_plain], labels=['Privileged', 'Underprivileged'],
        title='Group', title_fontsize=10, fontsize=8, bbox_to_anchor=(1, 0)
    )

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'figure_A1_cad_samples.pdf'), bbox_inches='tight')
    plt.close()
    print("  Saved: figure_A1_cad_samples.pdf")


def figure_A2_woofnette_samples():
    """Figure A2: WoofNette Dataset Sample Images"""
    print("Generating Figure A2: WoofNette Sample Images...")

    # Class labels and display order matching paper (objects first row, dogs second row)
    label_dict = {
        0: 'Church',
        1: 'Garbage Truck',
        2: 'Gas Pump',
        3: 'Golf Ball',
        4: 'Parachute',
        5: 'Rhodesian Ridgeback',
        6: 'Australian Terrier',
        7: 'Border Terrier',
        8: 'Old English Sheepdog',
        9: 'Dingo'
    }

    # Class name to folder name mapping
    class_to_folder = {
        0: 'church',
        1: 'garbage truck',
        2: 'gas pump',
        3: 'golf ball',
        4: 'parachute',
        5: 'Rhodesian ridgeback',
        6: 'Australian terrier',
        7: 'Border terrier',
        8: 'Old English sheepdog',
        9: 'Dingo'
    }

    # Try local pilot images first, then fall back to the configured full dataset.
    pilot_dir = os.path.join(DATA_DIR, 'pilot_images')
    scratch_dir = resolve_optional_path(config['paths'].get('scratch_data'), base_dir=os.path.dirname(__file__))

    if os.path.exists(pilot_dir) and len(os.listdir(pilot_dir)) > 0:
        img_dir = pilot_dir
        use_pilot = True
    elif os.path.exists(scratch_dir):
        img_dir = scratch_dir
        use_pilot = False
    else:
        print("  Warning: No image directory found, skipping Figure A2")
        return

    try:
        from PIL import Image
    except ImportError:
        print("  Warning: PIL not available, skipping Figure A2")
        return

    np.random.seed(42)

    fig, axes = plt.subplots(2, 5, figsize=(16, 8))

    for c in range(10):
        row = 0 if c < 5 else 1
        col = c % 5

        ax = axes[row, col]

        # Get images for this class
        class_name = class_to_folder[c]
        if use_pilot:
            # Pilot images are named like "Australian terrier_123.png"
            class_images = [f for f in os.listdir(img_dir) if f.startswith(class_name + '_')]
        else:
            # Scratch has subdirectories
            class_path = os.path.join(img_dir, class_name)
            if os.path.exists(class_path):
                class_images = os.listdir(class_path)
            else:
                class_images = []

        if len(class_images) > 0:
            rand_img = np.random.choice(class_images)
            if use_pilot:
                img_path = os.path.join(img_dir, rand_img)
            else:
                img_path = os.path.join(img_dir, class_name, rand_img)

            img = Image.open(img_path)
            ax.imshow(img)
        else:
            ax.text(0.5, 0.5, 'No image', ha='center', va='center', transform=ax.transAxes)

        ax.axis('off')
        ax.set_title(label_dict[c], fontsize=16)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'figure_A2_woofnette_samples.pdf'), bbox_inches='tight')
    plt.close()
    print("  Saved: figure_A2_woofnette_samples.pdf")


def figure_1_weighting():
    """Figure 1: Instance Weighting Priors vs Threshold Distributions"""
    print("Generating Figure 1: Instance Weighting...")

    df_w = _load_results_csv('college_admission', 'weighting.csv')
    if df_w is None:
        return

    PRIORS = ['uniform', 'unbalanced', 'u-shape', 'inv-u', 'delta']
    DISTS = ['uniform', 'unbalanced', 'u-shape', 'inv-u', 'delta']
    DIST_LABELS = ['uniform', 'unbalanced', 'u-shaped', 'inv-u', r'$\delta$']

    color_list = ['forestgreen', 'goldenrod', 'deepskyblue', 'orchid', 'mediumvioletred']
    tick_markers = ['X', 'D', '*', 's', '+']

    fig, ax = plt.subplots(figsize=(9, 9))

    x_positions = np.arange(len(DISTS))

    # Baseline H-AI (red x markers)
    base_means = []
    base_stds = []
    for d in DISTS:
        vals = df_w[(df_w['threshold_dist'] == d)].groupby('seed')['baseline_hai_acc'].first().values
        base_means.append(vals.mean())
        base_stds.append(vals.std())

    ax.errorbar(x_positions, base_means, yerr=base_stds, marker='x', color='indianred',
               label='1 (baseline)', capsize=3, markersize=6, markeredgewidth=2,
               linewidth=1.5, linestyle=':', zorder=5)
    ax.fill_between(x_positions, np.array(base_means)-np.array(base_stds),
                   np.array(base_means)+np.array(base_stds), color='indianred', alpha=0.5)

    # Complementary H-AI for each IW prior
    for j, iw in enumerate(PRIORS):
        means = []
        stds = []
        for d in DISTS:
            vals = df_w[(df_w['threshold_dist'] == d) & (df_w['iw_prior'] == iw)]
            by_seed = vals.groupby('seed')['comp_hai_acc'].first().values
            means.append(by_seed.mean())
            stds.append(by_seed.std())

        col = color_list[j]
        marker = tick_markers[j]
        ax.errorbar(x_positions, means, yerr=stds, marker=marker, color=col,
                   label=PRIORS[j], capsize=2, markersize=6, markeredgewidth=2,
                   linewidth=1, linestyle=':', alpha=0.8)

        # Circle the optimal (diagonal) entry
        diag_idx = DISTS.index(iw) if iw in DISTS else -1
        if diag_idx >= 0:
            ax.scatter(x_positions[diag_idx], means[diag_idx],
                      s=200, facecolors='none', edgecolors='black', linewidths=2, zorder=10)

        # Lighter fill
        if iw == 'uniform':
            ax.fill_between(x_positions, np.array(means)-np.array(stds),
                           np.array(means)+np.array(stds), color=col, alpha=0.5)
        else:
            ax.fill_between(x_positions, np.array(means)-np.array(stds),
                           np.array(means)+np.array(stds), color=col, alpha=0.1)

    ax.set_xticks(x_positions)
    ax.set_xticklabels(DIST_LABELS, fontsize=FONTSIZE_TICKS, rotation=15)
    ax.set_xlabel('Self-Confidence Threshold Distribution', fontsize=FONTSIZE_LABELS)
    ax.set_ylabel('Accuracy', fontsize=FONTSIZE_LABELS+4)
    ax.tick_params(axis='y', labelsize=FONTSIZE_TICKS+4)
    ax.set_ylim(0.80, 0.91)

    # Color x-tick labels to match lines
    for ticklabel, tickcolor in zip(ax.get_xticklabels(), color_list):
        ticklabel.set_color(tickcolor)

    ax.legend(title='Instance Weights', title_fontsize=FONTSIZE_TICKS+2,
             fontsize=FONTSIZE_TICKS, loc='lower left', bbox_to_anchor=(0, 0.6))

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'figure_1_weighting.pdf'), bbox_inches='tight')
    plt.close()
    print("  Saved: figure_1_weighting.pdf")


def figure_2_expertise_overlap():
    """Figure 2: Expertise Overlap"""
    print("Generating Figure 2: Expertise Overlap...")

    df_eo = _load_results_csv('college_admission', 'expertise_overlap.csv')
    if df_eo is None:
        return

    overlap_order = ['v_high', 'high', 'med', 'low', 'v_low']
    metrics = [
        ('human_acc', 'Human', 'b', '--', 1.5, None),
        ('baseline_ai_acc', 'AI (Baseline)', COLOR_BASELINE, ':', 1.5, 'x'),
        ('comp_ai_acc', 'AI (Complementary)', COLOR_COMPLEMENTARY, ':', 1.5, 'x'),
        ('baseline_hai_acc', 'H-AI (Baseline)', 'crimson', '-', 2, '.'),
        ('comp_hai_acc', 'H-AI (Complementary)', 'forestgreen', '-', 2, '.'),
    ]

    fig, ax = plt.subplots(figsize=(11.69*0.85, 8.27*0.75))
    x = np.arange(len(overlap_order))

    for col, label, color, ls, lw, marker in metrics:
        means = [df_eo[df_eo['overlap'] == o][col].mean() for o in overlap_order]
        sems = [df_eo[df_eo['overlap'] == o][col].std() / np.sqrt(5) for o in overlap_order]
        ax.errorbar(x, means, yerr=sems, label=label, color=color, linestyle=ls,
                   marker=marker, markersize=8, capsize=3, linewidth=lw)

    ax.set_xticks(x)
    ax.set_xticklabels(overlap_order, fontsize=FONTSIZE_TICKS+4)
    ax.set_xlabel('Expertise Overlap', fontsize=FONTSIZE_LABELS)
    ax.set_ylabel('Accuracy', fontsize=FONTSIZE_LABELS+4)
    ax.tick_params(axis='y', labelsize=FONTSIZE_TICKS+4)

    # Multi-column legend outside figure at top (matching paper)
    legend_handles = [mlines.Line2D([], [], color='b', linestyle='dashed'),
                      mlines.Line2D([], [], color=COLOR_BASELINE, marker='x', linestyle='dashed'),
                      mlines.Line2D([], [], color=COLOR_COMPLEMENTARY, marker='x', linestyle='dashed'),
                      mlines.Line2D([], [], color='crimson', marker='.'),
                      mlines.Line2D([], [], color='forestgreen', marker='.')]
    legend_labels = ['Human', 'AI (Baseline)', 'AI (Complementary)',
                     'H-AI (Baseline)', 'H-AI (Complementary)']
    ax.legend(handles=legend_handles, labels=legend_labels,
              loc='lower center', bbox_to_anchor=(0.47, 1),
              fancybox=True, shadow=False, ncol=2, fontsize=20)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'figure_2_expertise_overlap.pdf'), bbox_inches='tight')
    plt.close()
    print("  Saved: figure_2_expertise_overlap.pdf")


def figure_3_confidence_calibration():
    """Figure 3: Confidence Calibration (CBIW vs ABIW)"""
    print("Generating Figure 3: Confidence Calibration...")

    df_cc = _load_results_csv('college_admission', 'confidence_calibration.csv')
    if df_cc is None:
        return

    df_cc['calib_label'] = df_cc.apply(lambda r: f"({r['lambda']:.1f}, {r['omega']:.1f})", axis=1)
    calib_order = ['(1.0, 1.0)', '(0.7, 1.0)', '(0.4, 1.0)', '(0.1, 1.0)',
                   '(1.0, 0.7)', '(1.0, 0.4)', '(1.0, 0.1)',
                   '(0.7, 0.7)', '(0.4, 0.4)', '(0.1, 0.1)']

    metrics = [
        ('human_acc', 'Human', 'b', '--', 1.5, None),
        ('baseline_ai_acc', 'AI (Baseline)', COLOR_BASELINE, ':', 1.5, 'x'),
        ('cbiw_ai_acc', 'AI (CBIW)', COLOR_COMPLEMENTARY, ':', 1.5, 'x'),
        ('abiw_ai_acc', 'AI (ABIW)', 'goldenrod', ':', 1.5, 'x'),
        ('baseline_hai_acc', 'H-AI (Baseline)', 'crimson', '-', 2, '.'),
        ('cbiw_hai_acc', 'H-AI (CBIW)', 'forestgreen', '-', 2, '.'),
        ('abiw_hai_acc', 'H-AI (ABIW)', 'goldenrod', '-', 2, '.'),
    ]

    fig, ax = plt.subplots(figsize=(11.69*0.85, 8.27*0.75))
    x = np.arange(len(calib_order))

    for col, label, color, ls, lw, marker in metrics:
        means = [df_cc[df_cc['calib_label'] == c][col].mean() for c in calib_order]
        sems = [df_cc[df_cc['calib_label'] == c][col].std() / np.sqrt(5) for c in calib_order]
        ax.errorbar(x, means, yerr=sems, label=label, color=color, linestyle=ls,
                   marker=marker, markersize=6, capsize=2, linewidth=lw)

    ax.set_xticks(x)
    ax.set_xticklabels(calib_order, rotation=45, ha='right', fontsize=FONTSIZE_TICKS-2)
    ax.set_xlabel(r'Self-Confidence Parameters ($\lambda$, $\omega$)', fontsize=FONTSIZE_LABELS)
    ax.set_ylabel('Accuracy', fontsize=FONTSIZE_LABELS+4)
    ax.tick_params(axis='y', labelsize=FONTSIZE_TICKS+4)

    # Multi-column legend outside figure at top (matching paper)
    legend_handles = [mlines.Line2D([], [], color='b', linestyle='dashed'),
                      mlines.Line2D([], [], color=COLOR_BASELINE, marker='x', linestyle='dashed'),
                      mlines.Line2D([], [], color=COLOR_COMPLEMENTARY, marker='x', linestyle='dashed'),
                      mlines.Line2D([], [], color='goldenrod', marker='x', linestyle='dashed'),
                      mlines.Line2D([], [], color='crimson', marker='.'),
                      mlines.Line2D([], [], color='forestgreen', marker='.'),
                      mlines.Line2D([], [], color='goldenrod', marker='.')]
    legend_labels = ['Human', 'AI (Baseline)', 'AI (CBIW)', 'AI (ABIW)',
                     'H-AI (Baseline)', 'H-AI (CBIW)', 'H-AI (ABIW)']
    ax.legend(handles=legend_handles, labels=legend_labels,
              loc='lower center', bbox_to_anchor=(0.5, 1),
              fancybox=True, shadow=False, ncol=4, fontsize=16)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'figure_3_confidence_calibration.pdf'), bbox_inches='tight')
    plt.close()
    print("  Saved: figure_3_confidence_calibration.pdf")


def figure_A3_threshold_variation():
    """Figure A3: Threshold Variation"""
    print("Generating Figure A3: Threshold Variation...")

    df_tv = _load_results_csv('college_admission', 'threshold_variation.csv')
    if df_tv is None:
        return

    thresh_order = ['v_high', 'high', 'med', 'low', 'v_low']
    metrics = [
        ('human_acc', 'Human', 'b', '--', 1.5, None),
        ('baseline_ai_acc', 'AI (Baseline)', COLOR_BASELINE, ':', 1.5, 'x'),
        ('comp_ai_acc', 'AI (Complementary)', COLOR_COMPLEMENTARY, ':', 1.5, 'x'),
        ('baseline_hai_acc', 'H-AI (Baseline)', 'crimson', '-', 2, '.'),
        ('comp_hai_acc', 'H-AI (Complementary)', 'forestgreen', '-', 2, '.'),
    ]

    fig, ax = plt.subplots(figsize=(11.69*0.85, 8.27*0.75))
    x = np.arange(len(thresh_order))

    for col, label, color, ls, lw, marker in metrics:
        means = [df_tv[df_tv['threshold_level'] == t][col].mean() for t in thresh_order]
        sems = [df_tv[df_tv['threshold_level'] == t][col].std() / np.sqrt(5) for t in thresh_order]
        ax.errorbar(x, means, yerr=sems, label=label, color=color, linestyle=ls,
                   marker=marker, markersize=8, capsize=3, linewidth=lw)

    ax.set_xticks(x)
    ax.set_xticklabels(thresh_order, fontsize=FONTSIZE_TICKS+4)
    ax.set_xlabel('Self-Confidence Threshold', fontsize=FONTSIZE_LABELS)
    ax.set_ylabel('Accuracy', fontsize=FONTSIZE_LABELS+4)
    ax.tick_params(axis='y', labelsize=FONTSIZE_TICKS+4)

    # Multi-column legend outside figure at top (matching paper)
    legend_handles = [mlines.Line2D([], [], color='b', linestyle='dashed'),
                      mlines.Line2D([], [], color=COLOR_BASELINE, marker='x', linestyle='dashed'),
                      mlines.Line2D([], [], color=COLOR_COMPLEMENTARY, marker='x', linestyle='dashed'),
                      mlines.Line2D([], [], color='crimson', marker='.'),
                      mlines.Line2D([], [], color='forestgreen', marker='.')]
    legend_labels = ['Human', 'AI (Baseline)', 'AI (Complementary)',
                     'H-AI (Baseline)', 'H-AI (Complementary)']
    ax.legend(handles=legend_handles, labels=legend_labels,
              loc='lower center', bbox_to_anchor=(0.47, 1),
              fancybox=True, shadow=False, ncol=2, fontsize=20)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'figure_A3_threshold_variation.pdf'), bbox_inches='tight')
    plt.close()
    print("  Saved: figure_A3_threshold_variation.pdf")


def table_1_main_results():
    """Table 1: Main HAI Experiment Results"""
    print("\nGenerating Table 1: Main HAI Results...")

    df_hai = pd.read_csv(f'{DATA_DIR}/hai_experiment.csv')
    df_hai['image_category'] = df_hai['imageName'].apply(lambda x: x.rsplit('_', 1)[0])
    df_hai['is_dog'] = df_hai['image_category'].isin(DOGS)

    def analyze_subset(df, label):
        df_base = df[df['treatment'] == 0]
        df_comp = df[df['treatment'] == 1]

        ai_base = df_base['model_correct'].mean()
        ai_comp = df_comp['model_correct'].mean()
        team_base = df_base['correct'].mean()
        team_comp = df_comp['correct'].mean()

        f_ai, p_ai = f_oneway(df_base['model_correct'].astype(float),
                              df_comp['model_correct'].astype(float))
        f_team, p_team = f_oneway(df_base['correct'].astype(float),
                                  df_comp['correct'].astype(float))

        return {
            'Subset': label,
            'AI_Std': f'{ai_base:.3f}',
            'AI_Comp': f'{ai_comp:.3f}',
            'p_AI': f'{p_ai:.4g}',
            'Team_Std': f'{team_base:.3f}',
            'Team_Comp': f'{team_comp:.3f}',
            'p_Team': f'{p_team:.4g}'
        }

    results = []
    results.append(analyze_subset(df_hai[df_hai['image_category'].isin(OBJECTS)], 'Objects'))
    results.append(analyze_subset(df_hai[df_hai['image_category'].isin(DOGS)], 'Dogs'))
    results.append(analyze_subset(df_hai, 'Overall'))

    df_results = pd.DataFrame(results)
    print(df_results.to_string(index=False))

    # Save as CSV
    df_results.to_csv(os.path.join(FIGURES_DIR, 'table_1_results.csv'), index=False)
    print("  Saved: table_1_results.csv")

    return df_results


def figure_A5_per_class():
    """Figure A5: Per-Class Performance Breakdown"""
    print("Generating Figure A5: Per-Class Breakdown...")

    df_hai = pd.read_csv(f'{DATA_DIR}/hai_experiment.csv')
    df_hai['image_category'] = df_hai['imageName'].apply(lambda x: x.rsplit('_', 1)[0])

    fig, axes = plt.subplots(2, 1, figsize=(20, 10), sharex=True)

    x = np.arange(len(DISPLAY_ORDER))
    width = 0.3

    # H-AI Team Performance
    ax = axes[0]
    team_std, team_comp = [], []
    team_std_se, team_comp_se = [], []

    for c in DISPLAY_ORDER:
        df_c = df_hai[df_hai['image_category'] == c]
        base = df_c[df_c['treatment'] == 0]['correct'].astype(float)
        comp = df_c[df_c['treatment'] == 1]['correct'].astype(float)
        team_std.append(base.mean())
        team_comp.append(comp.mean())
        team_std_se.append(base.sem())
        team_comp_se.append(comp.sem())

    ax.bar(x - width/2, team_std, width, yerr=team_std_se, label='Standard',
           color=COLOR_BASELINE, capsize=3, linewidth=0)
    ax.bar(x + width/2, team_comp, width, yerr=team_comp_se, label='Complementary',
           color=COLOR_COMPLEMENTARY, capsize=3, hatch='//', linewidth=0)
    ax.set_ylabel('Accuracy', fontsize=FONTSIZE_LABELS+4)
    ax.set_ylim(0.3, 1.0)
    ax.set_title('H-AI Team Performance', fontsize=FONTSIZE_TITLE)
    ax.tick_params(axis='y', labelsize=FONTSIZE_TICKS)
    ax.set_xticklabels([])

    # AI Performance
    ax = axes[1]
    ai_std, ai_comp = [], []
    ai_std_se, ai_comp_se = [], []

    for c in DISPLAY_ORDER:
        df_c = df_hai[df_hai['image_category'] == c]
        base = df_c[df_c['treatment'] == 0]['model_correct'].astype(float)
        comp = df_c[df_c['treatment'] == 1]['model_correct'].astype(float)
        ai_std.append(base.mean())
        ai_comp.append(comp.mean())
        ai_std_se.append(base.sem())
        ai_comp_se.append(comp.sem())

    ax.bar(x - width/2, ai_std, width, yerr=ai_std_se, label='Standard',
           color=COLOR_BASELINE, capsize=3, linewidth=0)
    ax.bar(x + width/2, ai_comp, width, yerr=ai_comp_se, label='Complementary',
           color=COLOR_COMPLEMENTARY, capsize=3, hatch='//', linewidth=0)
    ax.set_ylabel('Accuracy', fontsize=FONTSIZE_LABELS+4)
    ax.set_ylim(0.3, 1.0)
    ax.set_title('AI Performance', fontsize=FONTSIZE_TITLE)
    ax.tick_params(axis='y', labelsize=FONTSIZE_TICKS)

    ax.set_xticks(x - width/4)
    xlabels = [SHORT_NAMES[c] for c in DISPLAY_ORDER]
    ax.set_xticklabels(xlabels, fontsize=FONTSIZE_TICKS)

    ax.legend(['Standard', 'Complementary'], fontsize=FONTSIZE_LABELS+4,
             loc='upper center', bbox_to_anchor=(0.5, -0.15),
             fancybox=True, shadow=False, ncol=2)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'figure_A5_per_class.pdf'), bbox_inches='tight')
    plt.close()
    print("  Saved: figure_A5_per_class.pdf")


def figure_overall_hai():
    """Overall H-AI Team Performance Bar Chart"""
    print("Generating Overall H-AI Team Bar Chart...")

    df_hai = pd.read_csv(f'{DATA_DIR}/hai_experiment.csv')
    df_base = df_hai[df_hai['treatment'] == 0]
    df_comp = df_hai[df_hai['treatment'] == 1]

    fig, ax = plt.subplots(figsize=(5, 5))

    x = ['Standard', 'Complementary']
    x_pos = np.arange(len(x))
    y = [df_base['correct'].mean(), df_comp['correct'].mean()]
    y_err = [df_base['correct'].sem(), df_comp['correct'].sem()]

    ax.bar(x_pos, y, yerr=y_err, width=0.5,
           color=[COLOR_BASELINE, COLOR_COMPLEMENTARY],
           capsize=5, hatch=['', '//'])

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x, fontsize=FONTSIZE_TICKS)
    ax.set_xlabel('Treatment', fontsize=FONTSIZE_LABELS)
    ax.set_ylabel('Accuracy', fontsize=FONTSIZE_LABELS)
    ax.set_ylim(0.6, 0.8)
    ax.tick_params(axis='y', labelsize=FONTSIZE_TICKS)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'figure_overall_hai.pdf'), bbox_inches='tight')
    plt.close()
    print("  Saved: figure_overall_hai.pdf")


def figure_A4_simulation():
    """Figure A4: WoofNette Simulation (if results available)"""
    df_sim = _load_results_csv('woofnette', 'simulation.csv')
    if df_sim is None:
        print("Figure A4: Simulation results not available yet (simulation still running)")
        return

    print("Generating Figure A4: WoofNette Simulation...")

    # Simulation values are stored as percentages (0-100); convert to fraction for plotting
    pct_cols = ['human_acc', 'baseline_ai_acc', 'comp_ai_acc', 'baseline_hai_acc', 'comp_hai_acc']
    df_sim = df_sim.copy()
    df_sim[pct_cols] = df_sim[pct_cols] / 100.0

    for t_dist in df_sim['threshold_dist'].unique():
        df_sub = df_sim[df_sim['threshold_dist'] == t_dist]
        acc_order = sorted(df_sub['target_acc'].unique())
        acc_labels = {0.35: 'v_low', 0.50: 'low', 0.65: 'med', 0.80: 'high', 0.95: 'v_high'}

        # Paper style: (9,9) figure matching old woofnette_simulator.ipynb
        fig, ax = plt.subplots(figsize=(9, 9))
        x = np.arange(len(acc_order))

        # (col, label, color, linestyle, linewidth, marker)
        # Paper colors: b/lightcoral/mediumseagreen/crimson/forestgreen
        # Paper labels: Human / AI (Standard) / AI (Complementary) / H-AI Team (Standard) / H-AI Team (Complementary)
        metrics = [
            ('human_acc',        'Human',                    'b',              '--', 1.5, None),
            ('baseline_ai_acc',  'AI (Standard)',            COLOR_BASELINE,   '--', 1.5, 'x'),
            ('comp_ai_acc',      'AI (Complementary)',       COLOR_COMPLEMENTARY, '--', 1.5, 'x'),
            ('baseline_hai_acc', 'H-AI Team (Standard)',    'crimson',        '-',  2,   '.'),
            ('comp_hai_acc',     'H-AI Team (Complementary)', 'forestgreen',  '-',  2,   '.'),
        ]

        for col, label, color, ls, lw, marker in metrics:
            means = np.array([df_sub[df_sub['target_acc'] == a][col].mean() for a in acc_order])
            sems  = np.array([df_sub[df_sub['target_acc'] == a][col].sem()  for a in acc_order])
            ax.plot(x, means, color=color, linestyle=ls, linewidth=lw,
                    marker=marker, markersize=8)
            ax.fill_between(x, means - sems, means + sems, color=color, alpha=0.3)

        ax.set_xticks(x)
        ax.set_xticklabels([acc_labels.get(a, str(a)) for a in acc_order], rotation=30)
        ax.set_xlabel('Target AI Accuracy',
                      fontdict={'family': 'monospace', 'color': 'k', 'size': 30})
        ax.set_ylabel('Accuracy',
                      fontdict={'family': 'monospace', 'color': 'k', 'size': 30})
        ax.tick_params(axis='x', labelsize=24)
        ax.tick_params(axis='y', labelsize=24)

        # Legend matching paper (lower right, manual handles to allow fill-band lines)
        legend_handles = [
            mlines.Line2D([], [], color='b',              linestyle='dashed'),
            mlines.Line2D([], [], color=COLOR_BASELINE,   linestyle='dashed', marker='x'),
            mlines.Line2D([], [], color=COLOR_COMPLEMENTARY, linestyle='dashed', marker='x'),
            mlines.Line2D([], [], color='crimson',        marker='.'),
            mlines.Line2D([], [], color='forestgreen',    marker='.'),
        ]
        legend_labels = ['Human', 'AI (Standard)', 'AI (Complementary)',
                         'H-AI Team (Standard)', 'H-AI Team (Complementary)']
        ax.legend(handles=legend_handles, labels=legend_labels,
                  loc='lower right', fancybox=True, shadow=False, ncol=1, fontsize=18)

        dist_label = 'uniform' if 'uniform' in t_dist else 'delta'

        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES_DIR, f'figure_A4_simulation_{dist_label}.pdf'), bbox_inches='tight')
        plt.close()
        print(f"  Saved: figure_A4_simulation_{dist_label}.pdf")


def confusion_matrix_plot():
    """Human Confusion Matrix from Pilot Study"""
    print("Generating Confusion Matrix...")

    cm_path = f'{DATA_DIR}/cm_normalized.npy'
    if not os.path.exists(cm_path):
        print("  Confusion matrix not found, skipping...")
        return

    cm = np.load(cm_path)

    # Class labels matching the original int2class mapping
    CLASS_ORDER = ['church', 'Rhodesian ridgeback', 'golf ball', 'parachute',
                   'Border terrier', 'Old English sheepdog', 'Dingo',
                   'garbage truck', 'gas pump', 'Australian terrier']

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, cmap='Blues', aspect='auto')

    ax.set_xlabel('Predicted', fontsize=FONTSIZE_LABELS)
    ax.set_ylabel('Actual', fontsize=FONTSIZE_LABELS)
    ax.set_xticks(np.arange(len(CLASS_ORDER)))
    ax.set_yticks(np.arange(len(CLASS_ORDER)))
    ax.set_xticklabels(CLASS_ORDER, rotation=45, ha='right', fontsize=10)
    ax.set_yticklabels(CLASS_ORDER, fontsize=10)

    # Annotate
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = 'white' if cm[i, j] > 0.5 else 'black'
            ax.text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center',
                   color=color, fontsize=8)

    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    cbar.ax.set_ylabel('Proportion', rotation=-90, va='bottom', fontsize=FONTSIZE_TICKS)

    ax.set_title('Human Confusion Matrix (Pilot Study)', fontsize=FONTSIZE_TITLE)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'confusion_matrix.pdf'), bbox_inches='tight')
    plt.close()
    print("  Saved: confusion_matrix.pdf")


if __name__ == '__main__':
    print("="*60)
    print("Generating figures from current results")
    print("="*60)

    # College Admission figures
    figure_A1_cad_samples()
    figure_A2_woofnette_samples()
    figure_1_weighting()
    figure_2_expertise_overlap()
    figure_3_confidence_calibration()
    figure_A3_threshold_variation()

    # Human Subject Experiment figures
    table_1_main_results()
    figure_A5_per_class()
    figure_overall_hai()
    confusion_matrix_plot()

    # WoofNette Simulation (if available)
    figure_A4_simulation()

    print("\n" + "="*60)
    print(f"All figures saved to: {FIGURES_DIR}")
    print("="*60)
