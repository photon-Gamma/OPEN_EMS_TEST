# -*- coding: utf-8 -*-
"""--dump-z で保存した電界 (Et.h5) から、伝搬アニメーションとプレーン間の電界図を作る。h5py と pillow が必要。
  python fields.py results/raw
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
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Rectangle
from scipy.interpolate import RegularGridInterpolator as RGI

R = sys.argv[1] if len(sys.argv) > 1 else 'results/raw'
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
plt.rcParams.update({'font.family': ['Noto Sans JP', 'Hiragino Sans', 'Yu Gothic', 'sans-serif'], 'font.size': 9, 'axes.titlesize': 10,
                     'axes.unicode_minus': False, 'axes.titlelocation': 'left'})


def load(n):
    with h5py.File(f'{R}/{n}/Et.h5') as h:
        d = h['FieldData/TD']; ks = sorted(d)
        t = np.array([np.ravel(d[k].attrs['time'])[0] for k in ks])
        E = np.array([np.squeeze(d[k][()])[2] for k in ks])         # Ez
        return h['Mesh/x'][()].ravel() * 1e3, h['Mesh/y'][()].ravel() * 1e3, t, E


def regrid(x, y, E, X, Y):
    P = np.stack(np.meshgrid(X, Y, indexing='ij'), -1)
    return np.array([RGI((x, y), e, bounds_error=False, fill_value=None)(P) for e in E])


# ---- 1. 100mm線路を伝わるパルス
x, y, t, E = load('LEN100'); k = t < 1e-9
X, Y = np.linspace(8, 112, 420), np.linspace(-12, -4, 61); F = regrid(x, y, E[k], X, Y); F = -F / abs(F).max(); T = t[k] * 1e12
fig, ax = plt.subplots(2, 1, figsize=(8, 3.9), dpi=110, sharex=True, gridspec_kw=dict(height_ratios=[1, 1.35]), layout='constrained')
im = ax[0].imshow(F[0].T, origin='lower', extent=[-2, 102, -4, 4], aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1)
[ax[0].axhline(s * .19, color='k', lw=.5) for s in (1, -1)]; ax[0].set(ylabel='幅方向 (mm)'); ti = ax[0].set_title('')
ln, = ax[1].plot(X - 10, F[0][:, 30], color='#1F3864', lw=1.8)
ax[1].set(xlim=(-2, 102), ylim=(-.2, 1.1), xlabel='入力端からの距離 (mm)', ylabel='配線直下の電界 (相対値)'); ax[1].grid(alpha=.25)


def up(i):
    im.set_data(F[i].T); ln.set_ydata(F[i][:, 30]); ti.set_text(f'100 mm配線を伝わるパルス   t = {T[i]:.0f} ps')


FuncAnimation(fig, up, len(T)).save(f'{FIG}/anim_line.gif', PillowWriter(12)); plt.close(fig)

# ---- 2. GNDプレーン間に漏れる電界 (50x35mm基板)
# (結果, 信号ビアの座標, 題, GNDビア, x方向の向き: 基板右端のクーポンは左右を反転して比べる)
CASE = [('VIA_D1_open_nogv', (22, -55), 'GNDビアなし', False, 1), ('VIA_D1_open', (22, -55), 'GNDビア 1 mm', True, 1)]
XX, YY = np.linspace(-20, 30, 201), np.linspace(-15, 20, 141); H, A, TT = [], [], None
F0 = 2.88e9                                                        # GNDビアなしで損失が大きい共振周波数
for n, (cx, cy), _, _, sx in CASE:
    x, y, t, E = load(n)
    x = (x - cx) * sx + cx
    if sx < 0:
        x, E = x[::-1], E[:, ::-1]
    H.append(regrid(x - cx, y - cy, E[t < 1.3e-9], XX, YY)); TT = t[t < 1.3e-9] * 1e12
    A.append(regrid(x - cx, y - cy, [abs((E * np.exp(-2j * np.pi * F0 * t)[:, None, None]).sum(0))], XX, YY)[0])
m = min(len(h) for h in H); v = np.percentile(abs(H[0]), 99.5); ex = [-20, 30, -15, 20]


def deco(a, s, gnd):
    a.set_title(s); a.set_xlabel('x (mm)'); a.plot([-15, 0], [0, 0], color='#FF5A4F', lw=1.3); a.plot([0, 15], [0, 0], color='#4FC3FF', lw=1.3); a.add_patch(Circle((0, 0), .5, fc='k'))
    if gnd:
        a.add_patch(Circle((0, -1), .5, fc='#2E9E57', ec='w', lw=.4))


fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.6), dpi=110, layout='constrained', sharey=True)
ims = [a.imshow(h[0].T, origin='lower', extent=ex, cmap='RdBu_r', vmin=-v, vmax=v) for a, h in zip(ax, H)]
[deco(a, c[2], c[3]) for a, c in zip(ax, CASE)]; ax[0].set_ylabel('y (mm)'); st = fig.suptitle(' ')


def up2(i):
    [q.set_data(h[i].T) for q, h in zip(ims, H)]; st.set_text(f'GNDプレーン間 (L2–L3) に漏れる電界   t = {TT[i]:.0f} ps')


FuncAnimation(fig, up2, m).save(f'{FIG}/anim_via.gif', PillowWriter(12)); plt.close(fig)
ref = np.percentile(A[0], 99.8)
fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.7), layout='constrained', sharey=True)
for a, z, c in zip(ax, A, CASE):
    q = a.imshow(20 * np.log10(z / ref).T, origin='lower', extent=ex, cmap='viridis', vmin=-40, vmax=0); deco(a, c[2], c[3])
ax[0].set_ylabel('y (mm)'); fig.colorbar(q, ax=ax, label='電界強度 (dB, 2.88 GHz)')
fig.savefig(f'{FIG}/fig5_cavity.png', dpi=220, bbox_inches='tight')
rms = [float(np.sqrt((z**2).mean())) for z in A]; print('プレーン間電界 (基板全面RMS, 2.88GHz): 1mm / なし =', round(20 * np.log10(rms[1] / rms[0]), 1), 'dB')
