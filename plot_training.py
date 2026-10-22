"""Regenerate B training diagnostics from the five archived CSV histories."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('runs/training_figures'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parent
    data, stats = [], []
    for seed in range(5):
        with (root / 'data/training/B_hybrid' / f'seed_{seed}.csv').open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 5000
        assert [int(r['episode']) for r in rows] == list(range(1, 5001))
        reward = np.array([float(r['reward']) for r in rows])
        dvr = np.array([float(r['dvr']) * 100 for r in rows])
        first, final = reward[:100].mean(), reward[-500:].mean()
        threshold = first + .9 * (final - first)
        smooth = np.convolve(reward, np.ones(100) / 100, 'valid')
        hit = None
        if final > first:
            for j in range(len(smooth) - 99):
                if np.all(smooth[j:j + 100] >= threshold):
                    hit = j + 100
                    break
        stats.append(dict(seed=seed, first100_reward=float(first), final500_reward=float(final),
                          threshold90=float(threshold), first_sustained_episode=hit))
        data.append((reward, dvr))
    assert [r['first_sustained_episode'] for r in stats] == [590, 454, 449, 471, 556]
    (args.out / 'convergence_statistics.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    plt.rcParams.update({'font.family': 'serif', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8), layout='constrained')
    for row in stats:
        axs[0].plot([row['seed']] * 2, [row['first100_reward'], row['final500_reward']], color='#b7bec3')
    x = np.arange(5)
    axs[0].scatter(x, [r['first100_reward'] for r in stats], facecolors='white', edgecolors='#596c75', label='First 100 episodes')
    axs[0].scatter(x, [r['final500_reward'] for r in stats], color='#bb6045', marker='D', label='Final 500 episodes')
    axs[0].set(xlabel='Training seed', ylabel='Mean episode reward', xticks=x)
    axs[0].legend(loc='upper center', bbox_to_anchor=(.5, 1.22), ncol=2, frameon=False, fontsize=9)
    hits = [r['first_sustained_episode'] for r in stats]
    axs[1].scatter(x, hits, marker='D', color='#287d81')
    for seed, hit in enumerate(hits):
        axs[1].annotate(str(hit), (seed, hit), xytext=(0, 7), textcoords='offset points', ha='center')
    axs[1].set(xlabel='Training seed', ylabel='First sustained 90% episode', xticks=x, ylim=(420, 630))
    fig.savefig(args.out / 'fig5_B_learning_summary.png', dpi=300)
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.7), layout='constrained')
    ep = np.arange(100, 5001)
    for ax, index, label, color in zip(axs, [1, 0], ['Training DVR (%)', 'Episode reward'], ['#287d81', '#bb6045']):
        smooth = np.stack([np.convolve(d[index], np.ones(100) / 100, 'valid') for d in data])
        mean, sd = smooth.mean(0), smooth.std(0, ddof=1)
        ax.plot(ep, mean, color=color, label='DDPG-DDQN')
        ax.fill_between(ep, mean - sd, mean + sd, color=color, alpha=.16)
        ax.set(xlabel='Training episode', ylabel=label, xlim=(0, 5000))
        ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.16), frameon=False)
    fig.savefig(args.out / 'fig6_B_training.png', dpi=300)
    plt.close(fig)
    print(json.dumps(stats, indent=2))

if __name__ == '__main__':
    main()
