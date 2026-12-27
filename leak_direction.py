# -*- coding: utf-8 -*-
"""電界がどの方向に漏れるかの図 figures/fig7_leak_direction.png を作る。
  python leak_direction.py results/raw
必要なケース (--dump-z -0.747 --section で計算): VIA_D1_open_nogv (GNDビアなし), VIA_D1_open (1 mm)
"""
import logging
import os
import sys
import h5py
import matplotlib
matplotlib.use('Agg')
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)      # 候補の日本語フォントがないという警告を出さない
import matplotlib.pyplot as plt
import numpy as np

R = sys.argv[1] if len(sys.argv) > 1 else 'results/raw'
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
C = ['VIA_D1_open_nogv', 'VIA_D1_open']; CX, CY = 22.0, -55.0          # 信号ビアの位置
plt.rcParams.update({'font.family': ['Noto Sans JP', 'Hiragino Sans', 'Yu Gothic', 'sans-serif'], 'font.size': 9, 'axes.titlesize': 10,
                     'axes.titlelocation': 'left', 'axes.unicode_minus': False})


def u_inc(n, f):                                                       # ポート1への入射電圧の周波数成分
    u, i = (np.loadtxt(f'{R}/{n}/port_{k}t_1', comments='%') for k in 'ui')
    ft = lambda a: (a[:, 1] * np.exp(-2j * np.pi * f * a[:, 0])).sum() * (a[1, 0] - a[0, 0])
    return abs(.5 * (ft(u) + 50 * ft(i)))


def amp(n, p, f):                                                      # |E| [V/m] (入射波1Vあたり)
    with h5py.File(f'{R}/{n}/{p}.h5') as h:
        d = h['FieldData/TD']; ks = sorted(d); t = np.array([np.ravel(d[k].attrs['time'])[0] for k in ks])
        E = np.array([np.squeeze(d[k][()]) for k in ks]); m = [h['Mesh/' + a][()].ravel() * 1e3 for a in 'xyz']
    w = np.exp(-2j * np.pi * f * t) * (t[1] - t[0])
    return m, np.sqrt((abs(np.tensordot(w, E, (0, 0)))**2).sum(0)) / u_inc(n, f)


fig, ax = plt.subplots(1, 3, figsize=(10, 3.1), layout='constrained', gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
for n, c, l, ls in zip(C, ('#C00000', '#1F3864'), ('GNDビアなし', 'GNDビア 1 mm'), ('-', '--')):
    m, A = amp(n, 'Eyz', 2.88e9); y = m[1] - CY; v = A[:, abs(m[2] + .747).argmin()]
    ax[0].plot(y, v, color=c, ls=ls, lw=1.8, label=l)
    print(l, ' ビアから3mmより外側の平均', round(float(v[(abs(y) > 3) & (y > -15) & (y < 20)].mean())), 'V/m')
ax[0].set(xlim=(-15, 20), ylim=(0, 1000), xlabel='y (mm)', ylabel='L2–L3中央の電界 (V/m)', title='ZY断面の比較 (x = 0, 2.88 GHz)')
ax[0].legend(frameon=False); ax[0].grid(alpha=.25); ax[0].spines[['top', 'right']].set_visible(False)
for a, f, s in zip(ax[1:], (2.88e9, 4.13e9), ('x方向に山と谷', 'y方向に山と谷')):
    m, A = amp(C[0], 'Et', f); x, y = m[0] - CX, m[1] - CY
    r = np.percentile(A[(x > -20) & (x < 30)][:, (y > -15) & (y < 20)], 99.5)
    q = a.pcolormesh(x, y, 20 * np.log10(np.maximum(A / r, 1e-6)).T, cmap='viridis', vmin=-40, vmax=0, shading='gouraud')
    a.plot([-15, 0], [0, 0], color='#FF5A4F', lw=1.5); a.plot([0, 15], [0, 0], color='#4FC3FF', lw=1.5); a.plot(0, 0, 'ko', ms=4)
    a.set(xlim=(-20, 30), ylim=(-15, 20), xlabel='x (mm)', ylabel='y (mm)', title=f'GNDビアなし {f / 1e9:.2f} GHz: {s}')
fig.colorbar(q, ax=ax[1:], label='電界強度 (dB)')
fig.savefig(f'{FIG}/fig7_leak_direction.png', dpi=200, bbox_inches='tight')
