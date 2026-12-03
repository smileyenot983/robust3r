#!/usr/bin/env python3
"""Render benchmark charts from the displayed HTML tables (no duplicated data)."""
from html.parser import HTMLParser
from pathlib import Path
import html
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'static/images/charts'
COLORS = {'Robust3R': '#2ca02c', 'MapAnything': '#1f77b4', 'Pow3R': '#ff7f0e'}


class BenchmarkTables(HTMLParser):
    def __init__(self):
        super().__init__()
        self.active = False
        self.tables = []
        self.row = None
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == 'section':
            self.active = dict(attrs).get('id') == 'quantitative'
        if not self.active:
            return
        if tag == 'table':
            self.tables.append([])
        elif tag == 'tr':
            self.row = []
        elif tag in ('td', 'th'):
            self.cell = ''

    def handle_data(self, data):
        if self.active and self.cell is not None:
            self.cell += data

    def handle_endtag(self, tag):
        if not self.active:
            return
        if tag in ('td', 'th') and self.cell is not None:
            self.row.append(self.cell.strip())
            self.cell = None
        elif tag == 'tr' and self.row is not None:
            self.tables[-1].append(self.row)
            self.row = None
        elif tag == 'section':
            self.active = False


def render(rows, stem, categorical):
    labels = rows[0][1:]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(5.4, 3.35), layout='constrained')
    fig.patch.set_alpha(0)
    ax.set_facecolor('none')
    for i, row in enumerate(rows[1:]):
        name, values = row[0], list(map(float, row[1:]))
        if categorical:
            ax.bar(x + (i - 1) * .23, values, width=.21, color=COLORS[name], label=name)
        else:
            ax.plot(x, values, color=COLORS[name], label=name, linewidth=2.2,
                    marker=['o', 's', '^'][i], markersize=5,
                    linestyle=['-', '--', '-.'][i])
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 4 if categorical else .17)
    ax.set_yticks([0, 1, 2, 3, 4] if categorical else [0, .04, .08, .12, .16])
    ax.set_ylabel('Chamfer distance ↓', color='#495665', fontsize=10)
    ax.set_xlabel('RGB availability' if categorical else 'Corruption severity',
                  color='#495665', fontsize=10, labelpad=9)
    ax.tick_params(axis='both', colors='#495665', labelsize=9, length=0, pad=7)
    ax.grid(axis='y', color='#dce3ec', linewidth=.7)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.27), ncol=3,
              frameon=False, fontsize=9, handlelength=1.6, columnspacing=1.4)
    path = OUTPUT / f'{stem}.svg'
    fig.savefig(path, metadata={'Date': None, 'Creator': 'Robust3R'})
    fig.savefig(f'/tmp/{stem}.png', dpi=150)
    plt.close(fig)
    # Keep exported charts accessible when opened independently.
    svg = path.read_text()
    title = 'ScanNet RGB dropout' if categorical else 'NeuralRGBD depth and camera corruption'
    desc = '; '.join(row[0] + ': ' + ', '.join(row[1:]) for row in rows[1:])
    svg = re.sub(r'(<svg\b[^>]*)(>)', r'\1 role="img" aria-labelledby="chart-title chart-desc"\2', svg, count=1)
    end = svg.index('>', svg.index('<svg')) + 1
    svg = svg[:end] + f'\n<title id="chart-title">{html.escape(title)}</title><desc id="chart-desc">{html.escape(desc)}</desc>' + svg[end:]
    path.write_text(svg)


if __name__ == '__main__':
    matplotlib.rcParams.update({'svg.fonttype': 'none', 'font.family': 'DejaVu Sans'})
    tables = BenchmarkTables()
    tables.feed((ROOT / 'index.html').read_text())
    assert len(tables.tables) == 2, 'Expected the two robustness benchmark tables'
    dropout = next(rows for rows in tables.tables if rows[0][1].startswith('Full RGB'))
    corruption = next(rows for rows in tables.tables if rows[0][1] == 'Clean')
    render(dropout, 'scannet-rgb-dropout', categorical=True)
    render(corruption, 'neuralrgbd-prior-corruption', categorical=False)
    print('Rendered both benchmark charts from the HTML table values.')
