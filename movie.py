# -*- coding: utf-8 -*-
"""信号の伝搬を動画 (MP4) にする。ffmpeg が必要。
  python movie.py results/raw
必要なケース (--open-edge 20 30 15 20 --dump-z -0.747 --section で計算):
  VIA_D1_open_nogv (なし), VIA_D1_open (1本), VIA_D1_open_g4d1 (4本)
"""
import logging
import os
import shutil
import sys
import h5py
import matplotlib
matplotlib.use('Agg')
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)      # 候補の日本語フォントがないという警告を出さない
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import SymLogNorm
from matplotlib.patches import Circle
from scipy.signal import resample

if not shutil.which('ffmpeg'):
    sys.exit('ffmpeg が見つかりません。インストールしてから、ターミナルを開き直してください (手順は 01_検証資料 の5章)。')
R = sys.argv[1] if len(sys.argv) > 1 else 'results/raw'
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
CASE = [('VIA_D1_open_nogv', 'GNDビアなし', []), ('VIA_D1_open', 'GNDビア 1本 (1 mm)', [(0, -1)]),
        ('VIA_D1_open_g4d1', 'GNDビア 4本 (1 mm)', [(a, b) for a in (-.707, .707) for b in (-.707, .707)])]
CX, CY, UPS = 22.0, -55.0, 4                 # 信号ビアの位置, コマの補間倍率
Z = dict(L1=0.0, L2=-.2, L3=-1.294, L4=-1.494)
plt.rcParams.update({'font.family': ['Noto Sans JP', 'Hiragino Sans', 'Yu Gothic', 'sans-serif'], 'font.size': 13, 'axes.unicode_minus': False})
T1 = 1.6e-9


def load(n, p):
    with h5py.File(f'{R}/{n}/{p}.h5') as h:
        d = h['FieldData/TD']; ks = sorted(d); t = np.array([np.ravel(d[k].attrs['time'])[0] for k in ks])
        m = min(len(ks), int(2 * T1 / (t[1] - t[0])))
        E = np.array([np.squeeze(d[k][()])[2] for k in ks[:m]])
        x, y, z = (h['Mesh/' + a][()].ravel() * 1e3 for a in 'xyz')
    dt = t[1] - t[0]
    q = m // 4; w = np.ones(m); w[-q:] = np.cos(np.linspace(0, np.pi / 2, q))**2      # 終端をなめらかにしてから帯域制限補間
    return x - CX, y - CY, z, dt / UPS, resample(E * w[:, None, None], m * UPS, axis=0)


def edges(c):
    e = (c[1:] + c[:-1]) / 2
    return np.r_[2 * c[0] - e[0], e, 2 * c[-1] - e[-1]]


def zedge(z):
    e = edges(z)
    for v in Z.values():
        e[abs(e - v).argmin()] = v
    return e


D = [(load(n, 'Exz'), load(n, 'Et')) for n, *_ in CASE]
dt = D[0][0][3]; N = int(T1 / dt)
pk = max(abs(d[0][4][:N]).max() for d in D); lk = np.percentile(abs(D[0][1][4][:N]), 99.7)
fig, ax = plt.subplots(2, 3, figsize=(19.2, 10.8), dpi=100, layout='constrained', gridspec_kw=dict(height_ratios=[1, 1.35]), sharex=True)
im = []
for j, ((n, s, gv), (sec, top)) in enumerate(zip(CASE, D)):
    a = ax[0, j]; x, _, z, _, E = sec
    im.append((a.pcolormesh(edges(x), zedge(z), E[0].T, cmap='RdBu_r', norm=SymLogNorm(pk * 3e-3, vmin=-pk * .5, vmax=pk * .5), rasterized=True), E, dt / sec[3]))
    k = dict(solid_capstyle='butt', zorder=5)
    for l in ('L2', 'L3'):
        a.plot([-20, -.5], [Z[l]] * 2, color='#222', lw=2, **k); a.plot([.5, 30], [Z[l]] * 2, color='#222', lw=2, **k)
    a.plot([-15, 0], [0, 0], color='#E00000', lw=4, **k); a.plot([0, 15], [Z['L4']] * 2, color='#0070C0', lw=4, **k); a.plot([0, 0], [Z['L4'], 0], color='k', lw=3, **k)
    a.set(xlim=(-20, 30), ylim=(-2.1, .6), title=s); a.title.set_fontsize(18); a.set_yticks(list(Z.values()), ['L1 信号', 'L2 GND', 'L3 GND', 'L4 信号'] if j == 0 else [''] * 4)
    b = ax[1, j]; x, y, _, _, E = top
    im.append((b.pcolormesh(x, y, E[0].T, cmap='RdBu_r', vmin=-lk, vmax=lk, shading='gouraud', rasterized=True), E, dt / top[3]))
    b.plot([-15, 0], [0, 0], color='#E00000', lw=2.5); b.plot([0, 15], [0, 0], color='#0070C0', lw=2.5); b.add_patch(Circle((0, 0), .45, fc='k', zorder=6))
    for g in gv:
        b.add_patch(Circle(g, .35, fc='#2E9E57', ec='w', lw=.6, zorder=7))
    b.set(xlim=(-20, 30), ylim=(-15, 20), aspect='equal', xlabel='x (mm)')
ax[0, 0].set_ylabel('縦の断面 (厚みを拡大)'); ax[1, 0].set_ylabel('L2とL3の間 (上から見た図)  y (mm)')
st = fig.suptitle(' ', fontsize=20)
fig.canvas.draw()
w = FFMpegWriter(fps=25, codec='libx264', extra_args=['-pix_fmt', 'yuv420p', '-crf', '20', '-preset', 'medium', '-movflags', '+faststart'])
with w.saving(fig, f'{FIG}/movie_via.mp4', 100):
    for i in range(N):
        for q, E, r in im:
            q.set_array(E[min(int(round(i * r)), len(E) - 1)].T)
        st.set_text(f'信号がL1(赤)からビアを通ってL4(青)へ伝わる様子    t = {i * dt * 1e12:4.0f} ps')
        w.grab_frame()
print('frames', N, 'dt_ps', round(dt * 1e12, 2))
