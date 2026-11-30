"""Paper figures from audited stage-71 results (light mode, print).

Palette: categorical slots 1-2 of the reference palette, validated with the dataviz
validator (light surface #fcfcfb, all checks pass). Series also differ by marker
shape and are direct-labelled, so identity never relies on colour alone.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path('research/paper/figures')
SURFACE, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
BLUE, ORANGE = '#2a78d6', '#eb6834'


def style(ax, title, ylabel):
    ax.set_facecolor(SURFACE)
    ax.figure.set_facecolor(SURFACE)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis='y', color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc='left', color=INK, fontsize=11, pad=10)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.set_xlabel('Fraction of off-target (English) candidates, ρ', color=INK2, fontsize=9)


def load(path):
    s = json.loads(Path(path).read_text())['summary']
    rhos = [float(r) for r in s['per_rho']]
    return s, rhos, [s['per_rho'][str(r)] for r in rhos]


def crossover_figure():
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=200)
    for path, colour, marker, label in (('results/llm-gpu-threshold.json', BLUE, 'o', 'L4, r = 1.95 (primary)'),
                                         ('results/llm-gpu-threshold-t4.json', ORANGE, 's', 'T4, r = 3.24 (exploratory)')):
        s, rhos, e = load(path)
        y = [x['minus_random'] for x in e]
        lo = [m - x['ci95'][0] for m, x in zip(y, e)]
        hi = [x['ci95'][1] - m for m, x in zip(y, e)]
        ax.errorbar(rhos, y, yerr=[lo, hi], color=colour, marker=marker, markersize=6, linewidth=2,
                    capsize=3, elinewidth=1, label=label)
        ax.annotate(label.split(',')[0], (rhos[-1], y[-1]), xytext=(6, 0), textcoords='offset points',
                    color=INK, fontsize=9, va='center')
        c = s['primary']['crossover_rho']
        ax.axvline(c, color=colour, linewidth=1, linestyle=':')
    ax.axhline(0, color=INK2, linewidth=1)
    ax.text(0.0, 0.003, 'random better ↑', color=INK2, fontsize=8, va='bottom')
    ax.text(0.0, -0.003, 'alignment better ↓', color=INK2, fontsize=8, va='top')
    style(ax, 'Alignment minus random at equal cost (Qwen2.5-1.5B, stage 71)', 'Δ target loss (nats/token), 95% CI')
    ax.set_xlim(-.03, 1.0)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc='lower left')
    fig.tight_layout()
    fig.savefig(OUT / 'stage71_crossover.png', facecolor=SURFACE)


def decomposition_figure():
    _, rhos, e = load('results/llm-gpu-threshold.json')
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=200)
    gain = [-x['selection_term'] for x in e]
    cost = [x['throughput_term'] for x in e]
    ax.plot(rhos, gain, color=BLUE, marker='o', markersize=6, linewidth=2, label='Selection gain (−selection term)')
    ax.plot(rhos, cost, color=ORANGE, marker='s', markersize=6, linewidth=2, label='Cost of fewer updates (throughput term)')
    ax.annotate('selection gain', (rhos[-1], gain[-1]), xytext=(6, 0), textcoords='offset points', color=INK, fontsize=9, va='center')
    ax.annotate('cost of fewer updates', (rhos[-1], cost[-1]), xytext=(6, 0), textcoords='offset points', color=INK, fontsize=9, va='center')
    style(ax, 'Why the crossover happens (stage 71, L4)', 'nats/token')
    ax.set_xlim(-.03, 1.12)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc='upper left')
    fig.tight_layout()
    fig.savefig(OUT / 'stage71_decomposition.png', facecolor=SURFACE)


def summary(path):
    return json.loads(Path(path).read_text())['summary']


def offline_forest_figure():
    """Primary equal-cost contrast of every offline-filtering stage (73-79), read from the audited summaries."""
    s78 = summary('results/llm-supply-filter.json')['results']['levels']
    s79 = summary('results/llm-count-share-filter.json')['results']['cells']
    rows = [
        ('73  web pool only (raw)', summary('results/llm-web-filter.json')['primary']),
        ('74  + QA share 0.25, top quarter', summary('results/llm-qa-mix.json')['primary']),
        ('75  same pool, one pass over top N', summary('results/llm-once-filter.json')['primary']),
        ('76  8192 pool, 0.5B proxy scorer', summary('results/llm-cheap-filter.json')['primary']),
        ('77  DeepSeek-7B, self-scoring', summary('results/llm-deepseek-filter.json')['primary']),
        ('78  Q 2048 (of 8192)', s78['2048']['charged']),
        ('78  Q 1633 (of 8192)', s78['1633']['charged']),
        ('78  Q 1024 (of 8192)', s78['1024']['charged']),
        ('79  a: Q 256 of 4096', s79['a']['charged']),
        ('79  b: Q 512 of 4096', s79['b']['charged']),
        ('79  c: Q 512 of 8192', s79['c']['charged']),
        ('79  d: Q 1024 of 8192', s79['d']['charged']),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 4.6), dpi=200)
    ys = list(range(len(rows)))[::-1]
    for y, (label, r) in zip(ys, rows):
        m, (lo, hi) = r['mean'], r['ci95']
        ax.plot([lo, hi], [y, y], color=BLUE, linewidth=2, solid_capstyle='round')
        ax.plot([m], [y], marker='o', markersize=7, color=BLUE, markeredgecolor=SURFACE, markeredgewidth=2)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8, color=INK)
    style(ax, 'Offline filter minus random at equal cost (stages 73–79)', '')
    ax.grid(axis='y', visible=False)
    ax.grid(axis='x', color=GRID, linewidth=.8)
    ax.set_xlabel('Δ target loss (nats/token), 95% CI; left of 0 favours the filter', color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / 'offline_filter_forest.png', facecolor=SURFACE)


def count_figure():
    """Equal-cost advantage against the number of useful chunks (stages 78 and 79; separate targets, so two panels)."""
    s78 = summary('results/llm-supply-filter.json')['results']['levels']
    s79 = summary('results/llm-count-share-filter.json')['results']['cells']
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.6), dpi=200, sharey=True)

    def series(ax, xs, rs, colour, marker, label, at_start=False):
        y = [r['mean'] for r in rs]
        lo = [m - r['ci95'][0] for m, r in zip(y, rs)]
        hi = [r['ci95'][1] - m for m, r in zip(y, rs)]
        ax.errorbar(xs, y, yerr=[lo, hi], color=colour, marker=marker, markersize=7, linewidth=2,
                    capsize=3, elinewidth=1, markeredgecolor=SURFACE, markeredgewidth=1.5)
        i, dx, ha = (0, -8, 'right') if at_start else (-1, 8, 'left')
        ax.annotate(label, (xs[i], y[i]), xytext=(dx, 0), textcoords='offset points', color=INK, fontsize=8, va='center', ha=ha)

    levels = ['1024', '1633', '2048']
    series(a1, [int(q) for q in levels], [s78[q]['charged'] for q in levels], ORANGE, 's', 'M 8192')
    series(a2, [256 * .96, 512 * .96], [s79['a']['charged'], s79['b']['charged']], BLUE, 'o', 'M 4096', at_start=True)  # small x-dodge
    series(a2, [512 * 1.04, 1024 * 1.04], [s79['c']['charged'], s79['d']['charged']], ORANGE, 's', 'M 8192')
    for ax, title in ((a1, 'Stage 78: count at fixed pool size'), (a2, 'Stage 79: pool size × share')):
        style(ax, title, '')
        ax.set_xscale('log', base=2)
        ax.axhline(0, color=INK2, linewidth=1)
        ax.set_xlabel('Useful (in-format) chunks in the pool, Q', color=INK2, fontsize=9)
    a1.set_xticks([1024, 1633, 2048], ['1024', '1633', '2048'])
    a2.set_xticks([256, 512, 1024], ['256', '512', '1024'])
    a2.set_xlim(150, 1700)
    a1.set_xlim(900, 2900)
    a1.set_ylabel('Filter − random at equal cost\n(nats/token), 95% CI', color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / 'offline_count.png', facecolor=SURFACE)


if __name__ == '__main__':
    import sys
    OUT.mkdir(parents=True, exist_ok=True)
    if 'offline' not in sys.argv[1:]:
        crossover_figure()
        decomposition_figure()
    offline_forest_figure()
    count_figure()
