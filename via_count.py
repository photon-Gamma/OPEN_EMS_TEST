# -*- coding: utf-8 -*-
"""GNDビアの本数の比較。results/sparam/*.s2p から results/via_count.csv (表5, 表6) と figures/fig8_via_count.png を作る。
  python via_count.py
"""
import csv
import logging
import os
import matplotlib
matplotlib.use('Agg')
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)      # 候補の日本語フォントがないという警告を出さない
import matplotlib.pyplot as plt
import numpy as np
import si_analysis as si

HERE = os.path.dirname(os.path.abspath(__file__))
load = lambda n: si.load(os.path.join(HERE, 'results/sparam', n + '.s2p'))
dB = lambda x: 20 * np.log10(abs(x))
L = [load(n) for n in ('LEN25', 'LEN100')]; f = L[0][0]
al = 8.686 * si.gamma_from_two_lengths(*[si.s2abcd(*x[1:]) for x in L], .075).real      # まっすぐな配線の減衰 [dB/m]
extra = lambda n: -(dB(load(n)[2]) + al * .03)                                         # 30mm直線の減衰を引いた「余分な損失」

SMALL = [('VIA_D1_open_nogv', 'なし'), ('VIA_D1_open', '1本, 1 mm'), ('VIA_D1_open_st10', '1本, 1 mm + 外周10 mm間隔'), ('VIA_D1_open_g2d1', '2本, 1 mm'),
         ('VIA_D1_open_g4d2', '4本, 2 mm'), ('VIA_D1_open_g4d1', '4本, 1 mm'), ('VIA_D1_open_g4d1_st10', '4本, 1 mm + 外周10 mm間隔')]
WIDE = [('VIA_NONE', 'なし'), ('VIA_D1', '1本'), ('VIA_D1_g2d1', '2本'), ('VIA_D1_g4d1', '4本')]
r1, r2 = [], []
for n, s in SMALL:
    e, r = extra(n), dB(load(n)[1]); m = lambda a, b: round(float(e[(f >= a * 1e9) & (f <= b * 1e9)].max()), 2)
    r1.append([s, m(.3, 3), m(3, 6), m(6, 10), round(float(r[(f >= 3e8) & (f <= 5e9)].max()), 1)])
for n, s in WIDE:
    e, r = extra(n), dB(load(n)[1])
    r2.append([s] + [round(float(e[abs(f - q * 1e9) < 2.5e8].mean()), 2) for q in (1, 3, 5, 8)] + [round(float(r[f <= 5e9].max()), 1)])
with open(os.path.join(HERE, 'results/via_count.csv'), 'w', newline='', encoding='utf-8-sig') as g:
    w = csv.writer(g); w.writerow(['構成(50x35mm基板)', '最大の余分な損失_0.3-3GHz_dB', '3-6GHz_dB', '6-10GHz_dB', 'S11最大_0.3-5GHz_dB']); w.writerows(r1); w.writerow([])
    w.writerow(['構成(広い基板, 1mm)', '余分な損失_1GHz_dB', '3GHz', '5GHz', '8GHz', 'S11最大_5GHzまで']); w.writerows(r2)
[print(*r, sep=' | ') for r in r1 + r2]

plt.rcParams.update({'font.family': ['Noto Sans JP', 'Hiragino Sans', 'Yu Gothic', 'sans-serif'], 'font.size': 9, 'axes.titlesize': 10, 'axes.titlelocation': 'left',
                     'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'axes.grid': True, 'grid.alpha': .25})
fig, ax = plt.subplots(1, 2, figsize=(6.9, 3.1), layout='constrained'); k = f > 3e8
for n, s, c, ls in (('VIA_D1_open_nogv', 'なし', '#C00000', '-'), ('VIA_D1_open', '1本', '#ED7D31', '--'),
                    ('VIA_D1_open_g2d1', '2本', '#2E9E8F', '-.'), ('VIA_D1_open_g4d1', '4本', '#1F3864', '-')):
    for a in ax:
        a.plot(f[k] / 1e9, extra(n)[k], color=c, ls=ls, lw=1.5, label=s)
ax[0].set(xlim=(0, 10), ylim=(0, 4.2), xlabel='周波数 (GHz)', ylabel='余分な損失 (dB)', title='4本で共振の谷が消える'); ax[0].legend(title='GNDビア (1 mm)', ncols=2, loc='upper left')
ax[1].set(xlim=(0, 10), ylim=(0, .42), xlabel='周波数 (GHz)', title='縦軸を10倍に拡大')
fig.savefig(os.path.join(HERE, 'figures/fig8_via_count.png'), dpi=220, bbox_inches='tight')
