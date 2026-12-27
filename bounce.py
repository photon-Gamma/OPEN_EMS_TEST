# -*- coding: utf-8 -*-
"""グラウンドバウンス(L2-L3間の電圧)の図と表。kicad2openems.py --bounce の結果から作る。
  python bounce.py results/raw
出力: figures/fig9_bounce_path.png, fig10_bounce.png, fig11_bounce_quiet.png, fig12_bounce_small.png, results/bounce.csv
電圧はすべて「配線を1Vの信号(電流20mA)が進むとき」の値。
"""
import csv
import logging
import os
import sys
import matplotlib
matplotlib.use('Agg')
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)      # 候補の日本語フォントがないという警告を出さない
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import hankel2
import si_analysis as si

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'results/raw')
FIG = os.path.join(HERE, 'figures')
plt.rcParams.update({'font.family': ['Noto Sans JP', 'Hiragino Sans', 'Yu Gothic', 'sans-serif'], 'font.size': 9, 'axes.unicode_minus': False,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'axes.axisbelow': True, 'grid.color': '#e6e6e6', 'legend.frameon': False,
                     'axes.titlesize': 10, 'axes.titlelocation': 'left'})
I0 = 0.02                       # 1V / 50Ω
H, ER, TD = 1.094, 4.3, .02     # L2-L3間の厚さ[mm]、誘電体
AG = .15                        # GNDビアの半径 [mm]
DELAY = 15e-3 * 6.06e-9         # ポートから信号ビアまでの遅れ [s]
D4 = [(a * .7071, b * .7071) for a in (1, -1) for b in (1, -1)]
RED, ORANGE, TEAL, NAVY, BLUE, GRAY = '#c00000', '#ed7d31', '#2a9d8f', '#1f3864', '#2e75b6', '#7f7f7f'


def theory(f, r, h=H, gnd=(), lc=None):
    """広いプレーン間を円筒状に広がる波の電圧 [V]。電流 20mA、信号ビアから +y へ r [mm]。gnd: GNDビアの位置 [mm]
    GNDビアには、その表面で電圧が0になるだけの電流が流れるとして重ね合わせる。lc: GNDビアの途中に入れるL[H]とC[F]"""
    k = 2 * np.pi * f / si.C0 * np.sqrt(ER * (1 - 1j * TD)) * 1e-3
    A = 2 * np.pi * f * si.MU0 * h * 1e-3 / 4 * I0
    H0 = lambda d: hankel2(0, k * d)
    v = A * H0(r)
    if len(gnd):
        g = np.array(gnd, float); n = len(g)
        M = np.array([[H0(AG if i == j else np.hypot(*(g[i] - g[j]))) for j in range(n)] for i in range(n)]).transpose(2, 0, 1)
        if lc:                      # 表面の電圧が、LとCの直列インピーダンス×電流になる
            w = 2 * np.pi * f; M = M + ((1j * w * lc[0] + 1 / (1j * w * lc[1])) * I0 / A)[:, None, None] * np.eye(n)
        c = np.linalg.solve(M, np.array([H0(np.hypot(*q)) for q in g]).T[..., None])[..., 0]
        v = v - A * sum(c[:, i] * H0(np.hypot(g[i][0], r - g[i][1])) for i in range(n))
    return v


def load(name, file='bounce.csv'):
    p = os.path.join(RAW, name, file)
    a = np.loadtxt(p, delimiter=',', skiprows=1); h = open(p).readline().strip().split(',')[1::2]
    return a[:, 0], {(float(x[2:-5]) if x[0] == 'V' else x[:3]): a[:, 1 + 2 * i] + 1j * a[:, 2 + 2 * i] for i, x in enumerate(h)}


def wave(f, v, tr, tmax=8e-9):       # tmax が短いと、遅い立上りの始まりが範囲の外に出て値が狂う
    t, y, _ = si.step_response(f, v, tr, tmax)
    return (t - DELAY) * 1e9, y * 1e3            # ns, mV


def near(name):
    f, v = load(name); r = min(v)
    return f, v[r], r


# ---------------------------------------------------------------- 図9: しくみ
def fig_path():
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.3))
    for a, gv in zip(ax, (False, True)):
        a.set_axis_off(); a.set_xlim(-5, 5); a.set_ylim(-1.05, 4.35)
        zz = {'L1': 3.2, 'L2': 2.5, 'L3': .7, 'L4': 0}
        a.fill_between([-5, 5], 0, 3.2, color='#f7f1e1', zorder=0)
        for l in ('L2', 'L3'):
            for s in (-1, 1):
                a.plot([s * .45, s * 5], [zz[l]] * 2, color='#b87a2a', lw=5, solid_capstyle='butt', zorder=2)
        a.plot([-5, 0], [3.2] * 2, color='#333', lw=4, solid_capstyle='butt'); a.plot([0, 5], [0] * 2, color='#333', lw=4, solid_capstyle='butt')
        a.plot([0, 0], [0, 3.2], color='#333', lw=6, zorder=3)
        ar = lambda p, q, c, w=1.8: a.annotate('', q, p, arrowprops=dict(arrowstyle='-|>', color=c, lw=w, shrinkA=0, shrinkB=0), zorder=6)
        for x in (-4.3, -2.3):
            ar((x, 3.48), (x + 1.3, 3.48), RED); ar((x + 1.3, 2.78), (x, 2.78), BLUE)
        for x in (1.2, 3.2):
            ar((x, -.3), (x + 1.3, -.3), RED); ar((x + 1.3, .42), (x, .42), BLUE)
        ar((.28, 2.2), (.28, 1.0), RED)
        if gv:
            a.plot([-1, -1], [zz['L3'], zz['L2']], color=TEAL, lw=6, zorder=3); ar((-1.3, .95), (-1.3, 2.3), BLUE)
            a.text(-1.55, 1.6, '戻り電流は\nGNDビアを通る', ha='right', va='center', color=BLUE)
            a.text(1.0, 1.6, '電圧は小さい', va='center')
        else:
            for x, w in ((.8, 2), (1.5, 1.5), (2.2, 1.1), (-.8, 2), (-1.5, 1.5), (-2.2, 1.1)):
                a.annotate('', (x, 2.36), (x, .84), arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=w, ls=(0, (4, 2)), shrinkA=0, shrinkB=0), zorder=4)
            a.text(4.95, 1.6, 'この間の電圧が\nグラウンド\nバウンス', ha='right', va='center', color='k')
            a.text(-2.6, 1.6, '戻り電流\n(変位電流)', ha='right', va='center', color=BLUE)
        for l, z in zz.items():
            a.text(-5.1, z, l + (' GND' if l in ('L2', 'L3') else ''), ha='right', va='center', fontsize=8)
        a.text(-4.3, 3.72, '信号の電流', color=RED, fontsize=8.5); a.text(3.0, .98, '戻り電流' if gv else '', color=BLUE, fontsize=8.5)
        a.set_title('GNDビアあり: 導体を通って戻る' if gv else 'GNDビアなし: プレーンの間を広がりながら戻る', loc='left')
    fig.subplots_adjust(left=.07, right=.99, top=.9, bottom=.02, wspace=.2)
    fig.savefig(os.path.join(FIG, 'fig9_bounce_path.png'), dpi=200); plt.close(fig)


CASE = [  # 名前, 結果フォルダ, プレーン間隔, GNDビアの位置, 色, 線
    ('GNDビアなし', 'VIA_NONE_gb', H, [], RED, '-'), ('3 mmに1本', 'VIA_D3_gb', H, [(0, -3)], ORANGE, '--'),
    ('1 mmに1本', 'VIA_D1_gb', H, [(0, -1)], TEAL, '-.'), ('1 mmに4本', 'VIA_D1_g4d1_gb', H, D4, NAVY, '-')]
THIN = ('なし、間隔0.25 mm', 'VIA_NONE_core0.25_gb', .25, [], BLUE, '-')
CAP = ('1 mmにコンデンサ', 'VIA_D1_cap0.5n_gb', H, [(0, -1)], GRAY, '--')
LC = (.5e-9, 1e-9)              # コンデンサ: 0.5nH, 1nF
TR = (.1e-9, .3e-9, .5e-9, 1e-9)


def fig_bounce():
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.5))
    for n, d, h, g, c, ls in CASE:
        f, v, r = near(d)
        ax[0].plot(*wave(f, v, TR[0]), color=c, ls=ls, label=n)
        ax[2].loglog(f / 1e9, abs(v) / I0, color=c, ls=ls)
        ax[2].loglog(f / 1e9, abs(theory(f, r, h, g)) / I0, color='k', lw=.7, ls=':')
    for n, d, h, g, c, ls in (CASE[0], CAP, CASE[2], THIN):
        f, v, r = near(d)
        ax[1].plot(*wave(f, v, TR[0]), color=c, ls=ls, label=n)
    f, v, r = near(CAP[1]); ax[2].loglog(f / 1e9, abs(v) / I0, color=GRAY, ls='--'); ax[2].loglog(f / 1e9, abs(theory(f, r, H, CAP[3], LC)) / I0, color='k', lw=.7, ls=':')
    ax[2].axhline(2.5, color=GRAY, lw=1); ax[2].text(.0125, 3.1, '2.5 Ω(配線の5 %)', fontsize=8, color='#444')
    ax[2].plot([], [], 'k:', lw=.9, label='理論式'); ax[2].legend(fontsize=8, loc='lower right')
    for a, s in zip(ax, ('近く、多いほど小さい', 'GNDビアを置けないときの対策', '周波数ごとのインピーダンス')):
        a.set_title(s)
    for a in ax[:2]:
        a.set_xlim(-.2, 1.2); a.set_ylim(-10, 160); a.set_xlabel('信号がビアに届いてからの時間 (ns)'); a.set_ylabel('グラウンドバウンス (mV)'); a.legend(fontsize=8)
    ax[2].set_xlim(.01, 10); ax[2].set_ylim(.01, 40); ax[2].set_xlabel('周波数 (GHz)'); ax[2].set_ylabel('L2–L3間の電圧 ÷ 電流 (Ω)')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig10_bounce.png'), dpi=200); plt.close(fig)


QUIET = [('GNDビアなし', 'VIA_NONE_v5_gb', RED, '-'), ('なし、間隔0.25 mm', 'VIA_NONE_core0.25_v5_gb', BLUE, '-'),
         ('それぞれ1 mmに1本', 'VIA_D1_v5_gb', TEAL, '-.'), ('それぞれ1 mmに4本', 'VIA_D1_g4d1_v5_gb', NAVY, '-')]


def fig_quiet():
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3)); w = .2
    for i, (n, d, c, ls) in enumerate(QUIET):
        f, v = load(d, 'victim.csv')
        ax[0].plot(*wave(f, v['S41'], TR[0]), color=c, ls=ls, label=n)
        p = [8 * max(abs(wave(f, v[s], tr)[1]).max() for s in ('S31', 'S41')) for tr in TR[:3]]
        b = ax[1].bar(np.arange(3) + (i - 1.5) * w, p, w * .92, color=c); ax[1].bar_label(b, [f'{q:.0f}' if q >= 1 else f'{q:.1f}' for q in p], fontsize=7.5)
    ax[0].set_title('隣の1本が動いたとき(立上り0.1 ns)'); ax[0].set_xlim(-.2, 1.2); ax[0].set_xlabel('信号がビアに届いてからの時間 (ns)'); ax[0].set_ylabel('動いていない配線の電圧 (mV)'); ax[0].legend(fontsize=8)
    ax[1].set_title('周りの8本が同時に動いたとき(1本の8倍)'); ax[1].set_xticks(range(3), ['0.1 ns', '0.3 ns', '0.5 ns']); ax[1].set_xlabel('立上り時間(10–90 %)'); ax[1].set_ylabel('動いていない配線の最大電圧 (mV)')
    ax[1].grid(axis='x', visible=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig11_bounce_quiet.png'), dpi=200); plt.close(fig)


SMALL = [('GNDビアなし', 'VIA_D1_open_nogv_gb', RED, '-'), ('1 mmに1本', 'VIA_D1_open_gb', TEAL, '-.'), ('1 mmに4本', 'VIA_D1_open_g4d1_gb', NAVY, '-')]


def fig_small():
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    for n, d, c, ls in SMALL:
        f, v, r = near(d); k = f >= .3e9
        ax[0].semilogy(f[k] / 1e9, abs(v[k]) / I0, color=c, ls=ls, label=n)
        if 'nogv' not in d:             # GNDビアがあれば直流で0になるので、0.3GHz以下を直線で補って波形にできる
            ax[1].plot(*wave(f, lowfix(f, v), TR[0]), color=c, ls=ls, label=n)
    f, v, r = near('VIA_D1_gb'); ax[1].plot(*wave(f, v, TR[0]), color=GRAY, lw=1, label='1 mmに1本(広い基板)')
    ax[0].axhline(2.5, color=GRAY, lw=1); ax[0].set_xlim(.3, 7); ax[0].set_ylim(.05, 200)
    ax[0].set_title('50×35 mm基板: 共振で大きくなる'); ax[0].set_xlabel('周波数 (GHz)'); ax[0].set_ylabel('L2–L3間の電圧 ÷ 電流 (Ω)'); ax[0].legend(fontsize=8)
    ax[1].set_title('立上り0.1 nsの波形: 1本だと揺れが残る'); ax[1].set_xlim(-.2, 6); ax[1].set_xlabel('信号がビアに届いてからの時間 (ns)'); ax[1].set_ylabel('グラウンドバウンス (mV)'); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig12_bounce_small.png'), dpi=200); plt.close(fig)


def lowfix(f, v, f0=.3e9):
    i = int(np.argmin(abs(f - f0))); w = v.copy(); w[:i] = 1j * v[i].imag * f[:i] / f[i]
    return w


def table():
    rows = []
    for n, d, h, g, *_ in CASE + [THIN, CAP]:
        f, v, r = near(d); th = theory(f, r, h, g, LC if d == CAP[1] else None)
        pk = lambda q, tr: abs(wave(f, q, tr)[1]).max()
        rows.append([n, h, r] + [round(pk(v, tr), 1) for tr in TR] + [round(pk(th, tr), 1) for tr in TR]
                    + [round(abs(v[abs(f - q * 1e9).argmin()]) / I0, 2) for q in (.1, 1, 3, 5)])
    q = []
    for n, d, *_ in QUIET:
        f, v = load(d, 'victim.csv'); a = [max(abs(wave(f, v[s], tr)[1]).max() for s in ('S31', 'S41')) for tr in TR]
        q.append([n] + [round(x, 2) for x in a] + [round(8 * x, 1) for x in a])
    f, v = load('VIA_NONE_gb'); t = [[d] + [round(abs(wave(f, x, tr)[1]).max(), 1) for tr in TR] + [round(abs(wave(f, theory(f, d), tr)[1]).max(), 1) for tr in TR] for d, x in v.items()]
    s = []
    for n, d, *_ in SMALL:
        f, v, r = near(d); k = (f > .3e9) & (f < 7e9); i = np.argmax(np.where(k, abs(v), 0))
        s.append([n, round(abs(v[i]) / I0, 1), round(f[i] / 1e9, 2), '' if 'nogv' in d else round(abs(wave(f, lowfix(f, v), TR[0])[1]).max(), 1)])
    ns = [f'{x * 1e9:g}ns' for x in TR]
    with open(os.path.join(HERE, 'results/bounce.csv'), 'w', newline='', encoding='utf-8-sig') as g:
        w = csv.writer(g)
        w.writerow(['構成(広い基板)', 'L2-L3間隔_mm', '測る位置_mm'] + ['最大電圧_mV_立上り' + x for x in ns] + ['理論式_mV_' + x for x in ns] + [f'電圧÷電流_ohm_{x}GHz' for x in (.1, 1, 3, 5)]); w.writerows(rows)
        w.writerow([]); w.writerow(['信号ビアからの距離_mm(GNDビアなし)'] + ['最大電圧_mV_' + x for x in ns] + ['理論式_mV_' + x for x in ns]); w.writerows(t)
        w.writerow([]); w.writerow(['動いていない配線(5mm隣)'] + ['1本_mV_' + x for x in ns] + ['8本同時_mV_' + x for x in ns]); w.writerows(q)
        w.writerow([]); w.writerow(['50x35mm基板', '電圧÷電流の最大_ohm(0.3-7GHz)', 'その周波数_GHz', '最大電圧_mV_立上り0.1ns']); w.writerows(s)
    for r in rows + t + q + s:
        print(r)


if __name__ == '__main__':
    fig_path(); table(); fig_bounce(); fig_quiet(); fig_small()
