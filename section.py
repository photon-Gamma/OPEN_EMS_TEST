# -*- coding: utf-8 -*-
"""--section で保存した縦断面 (Exz.h5, Eyz.h5) から、深さ方向の電界分布図とアニメーションを作る。
  python section.py results/raw [周波数GHz]
必要なケース: VIA_D1_open_nogv (GNDビアなし) と VIA_D1_open (GNDビア1mm)。向きはどちらもKiCadの画面と同じ。
"""
import csv
import logging
import os
import sys
import h5py
import matplotlib
matplotlib.use('Agg')
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)      # 候補の日本語フォントがないという警告を出さない
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LogNorm, SymLogNorm

R = sys.argv[1] if len(sys.argv) > 1 else 'results/raw'
F0 = float(sys.argv[2]) * 1e9 if len(sys.argv) > 2 else 2.88e9
HERE = os.path.dirname(os.path.abspath(__file__)); FIG = os.path.join(HERE, 'figures')
CASE = [('VIA_D1_open_nogv', 'GNDビアなし', False), ('VIA_D1_open', 'GNDビア 1 mm', True)]
CX, CY = 22.0, -55.0                                   # 信号ビアの位置 (KiCadの座標。yは符号反転)
Z = dict(L1=0.0, L2=-.2, L3=-1.294, L4=-1.494)
plt.rcParams.update({'font.family': ['Noto Sans JP', 'Hiragino Sans', 'Yu Gothic', 'sans-serif'], 'font.size': 9, 'axes.titlesize': 10,
                     'axes.unicode_minus': False, 'axes.titlelocation': 'left'})


def load(n, plane):
    with h5py.File(f'{R}/{n}/{plane}.h5') as h:
        d = h['FieldData/TD']; ks = sorted(d)
        t = np.array([np.ravel(d[k].attrs['time'])[0] for k in ks])
        E = np.array([d[k][()] for k in ks])           # (時刻, 成分, x, y, z)
        m = {a: h['Mesh/' + a][()].ravel() * 1e3 for a in 'xyz'}
    E = E[:, :, :, 0, :] if plane == 'Exz' else E[:, :, 0, :, :]
    return (m['x'] - CX if plane == 'Exz' else m['y'] - CY), m['z'], t, E


def u_inc(n):                                          # ポート1への入射電圧の周波数成分
    u, i = (np.loadtxt(f'{R}/{n}/port_{k}t_1', comments='%') for k in 'ui')
    ft = lambda a: (a[:, 1] * np.exp(-2j * np.pi * F0 * a[:, 0])).sum() * (a[1, 0] - a[0, 0])
    return .5 * (ft(u) + 50 * ft(i))


def edges(c):
    e = (c[1:] + c[:-1]) / 2
    return np.r_[2 * c[0] - e[0], e, 2 * c[-1] - e[-1]]


def zedge(z):                                          # 銅箔の高さが必ずセルの境になるようにする
    e = edges(z)
    for v in Z.values():
        e[abs(e - v).argmin()] = v
    return e


def copper(a, plane, gv):
    k = dict(solid_capstyle='butt', zorder=5)
    lim = (-20, 30) if plane == 'Exz' else (-15, 20)
    for l in ('L2', 'L3'):
        a.plot([lim[0], -.5], [Z[l]] * 2, color='w', lw=1.6, **k); a.plot([.5, lim[1]], [Z[l]] * 2, color='w', lw=1.6, **k)
    if plane == 'Exz':
        a.plot([-15, 0], [0, 0], color='#FF5A4F', lw=2.4, **k); a.plot([0, 15], [Z['L4']] * 2, color='#4FC3FF', lw=2.4, **k)
    else:
        a.plot([-.19 - .15, .19 + .15], [0, 0], color='#FF5A4F', lw=2.4, **k); a.plot([-.34, .34], [Z['L4']] * 2, color='#4FC3FF', lw=2.4, **k)
        if gv:
            a.plot([-1, -1], [Z['L4'], 0], color='#4CD07D', lw=2, **k)
    a.plot([0, 0], [Z['L4'], 0], color='k', lw=2.2, **k); a.plot([0, 0], [Z['L4'], 0], color='w', lw=.7, zorder=6)
    a.set_xlim(*lim); a.set_ylim(-2.1, .6)


D = {n: {p: load(n, p) for p in ('Exz', 'Eyz')} for n, *_ in CASE}
A = {}
for n, *_ in CASE:
    ui = abs(u_inc(n))
    for p in ('Exz', 'Eyz'):
        s, z, t, E = D[n][p]; w = np.exp(-2j * np.pi * F0 * t) * (t[1] - t[0])
        A[n, p] = np.sqrt((abs(np.tensordot(w, E, (0, 0)))**2).sum(0)) / ui          # |E| [V/m] (入射波1Vあたり)

# ---- 図: 縦断面
fig, ax = plt.subplots(2, 2, figsize=(7.4, 5.2), layout='constrained', sharey=True, gridspec_kw=dict(width_ratios=[50, 35]))
for r, (n, s, gv) in zip(ax, CASE):
    for a, p, ttl in zip(r, ('Exz', 'Eyz'), ('配線に沿った断面 (y = 0)', '直交する断面 (x = 0)')):
        c, z, *_ = D[n][p]
        q = a.pcolormesh(edges(c), zedge(z), A[n, p].T, norm=LogNorm(10, 1e4), cmap='viridis', rasterized=True); copper(a, p, gv)
        a.set_title(f'{s}: {ttl}'); a.set_xlabel('x (mm)' if p == 'Exz' else 'y (mm)')
    r[0].set_yticks(list(Z.values()), [f'{k}  {v:.2f}' for k, v in Z.items()]); r[0].set_ylabel('深さ z (mm)')
fig.colorbar(q, ax=ax, label=f'電界強度 (V/m, 入射波1 Vあたり, {F0 / 1e9:.2f} GHz)', extend='both')
fig.savefig(f'{FIG}/fig6_section.png', dpi=220, bbox_inches='tight'); plt.close(fig)

# ---- 深さごとの値: 基板内の3つの層に分けて平均 (rms)
LAY = [('L1-L2 プリプレグ', -.2, 0), ('L2-L3 コア', -1.294, -.2), ('L3-L4 プリプレグ', -1.494, -1.294)]
AREA = [('L1配線の下 (x=-12~-3)', -12, -3), ('ビア近傍 (|x|<1)', -1, 1), ('L4配線の上 (x=3~12)', 3, 12), ('配線から外れた所 (x=20~29)', 20, 29)]
rows = []
for a, lo, hi in AREA:
    for l, zl, zh in LAY:
        v = []
        for n, *_ in CASE:
            c, z, *_ = D[n]['Exz']; dx, dz = np.diff(edges(c)), np.diff(zedge(z)); k, m = (c > lo) & (c < hi), (z > zl) & (z < zh)
            W = np.outer(dx[k], dz[m]); v.append(float(np.sqrt((A[n, 'Exz'][np.ix_(k, m)]**2 * W).sum() / W.sum())))
        rows.append([a, l, round(v[0]), round(v[1]), round(20 * np.log10(v[1] / v[0]), 1)])
with open(os.path.join(HERE, 'results/section_field.csv'), 'w', newline='', encoding='utf-8-sig') as g:
    w = csv.writer(g); w.writerow(['場所', '深さ', 'GNDビアなし_V/m', 'GNDビア1mm_V/m', '差_dB']); w.writerows(rows)
[print(*r, sep=' | ') for r in rows]

# ---- アニメーション: パルスがL1からL4へ移る様子 (Ez)
T = D[CASE[0][0]]['Exz'][2]; fr = np.where(T < 1.1e-9)[0]; fr = fr[fr < min(len(D[n]['Exz'][2]) for n, *_ in CASE)]
pk = max(abs(D[n]['Exz'][3][fr, 2]).max() for n, *_ in CASE)
fig, ax = plt.subplots(2, 1, figsize=(8, 4.6), dpi=100, layout='constrained', sharex=True); ims = []
for a, (n, s, gv) in zip(ax, CASE):
    c, z, _, E = D[n]['Exz']
    ims.append(a.pcolormesh(edges(c), zedge(z), E[fr[0], 2].T, cmap='RdBu_r', norm=SymLogNorm(pk * 3e-3, vmin=-pk * .5, vmax=pk * .5)))
    k = dict(solid_capstyle='butt', zorder=5)
    for l in ('L2', 'L3'):
        a.plot([-20, -.5], [Z[l]] * 2, color='#333', lw=1.4, **k); a.plot([.5, 30], [Z[l]] * 2, color='#333', lw=1.4, **k)
    a.plot([-15, 0], [0, 0], color='#C0392B', lw=2.4, **k); a.plot([0, 15], [Z['L4']] * 2, color='#1F77B4', lw=2.4, **k); a.plot([0, 0], [Z['L4'], 0], color='k', lw=2.2, **k)
    a.set(xlim=(-20, 30), ylim=(-2.1, .6), ylabel='深さ z (mm)', title=s); a.set_yticks(list(Z.values()), list(Z))
ax[1].set_xlabel('x (mm)'); st = fig.suptitle(' ')


def up(i):
    [q.set_array(D[n]['Exz'][3][fr[i], 2].T) for q, (n, *_) in zip(ims, CASE)]; st.set_text(f'縦断面の電界 (色は対数)   t = {T[fr[i]] * 1e12:.0f} ps')


FuncAnimation(fig, up, len(fr)).save(f'{FIG}/anim_section.gif', PillowWriter(10))
