# -*- coding: utf-8 -*-
"""results/sparam/*.s2p から、検証資料の数値表 (results/*.csv) と図 (figures/) を作る。
  python analyze.py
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
from scipy.signal import find_peaks

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import si_analysis as si

SP, OUT, FIG = (os.path.join(HERE, p) for p in ('results/sparam', 'results', 'figures'))
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.family': ['Noto Sans JP', 'Hiragino Sans', 'Yu Gothic', 'sans-serif'], 'font.size': 9,
                     'axes.titlesize': 10, 'axes.labelsize': 10, 'legend.fontsize': 8, 'legend.title_fontsize': 8,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlelocation': 'left', 'legend.frameon': False, 'axes.unicode_minus': False,
                     'savefig.dpi': 220, 'savefig.bbox': 'tight', 'axes.grid': True, 'grid.alpha': .25})
dB = lambda x: 20 * np.log10(abs(x))
H, ER, TAND = 0.2, 4.3, 0.02


def load(n):
    return si.load(os.path.join(SP, n + '.s2p'))


def table(name, head, rows):
    with open(os.path.join(OUT, name), 'w', newline='', encoding='utf-8-sig') as g:
        w = csv.writer(g); w.writerow(head); w.writerows(rows)
    print('\n' + name); print(' | '.join(head)); [print(' | '.join(str(c) for c in r)) for r in rows]


# ================================================================ 1. 配線長と減衰
D = {n: load(n) for n in ('LEN25', 'LEN50', 'LEN100', 'W015', 'W025', 'W060', 'W100')}
f = D['LEN25'][0]; G = f / 1e9
M = {k: si.s2abcd(v[1], v[2]) for k, v in D.items()}
ix = lambda q: int(np.argmin(abs(f - q * 1e9)))
g = si.gamma_from_two_lengths(M['LEN25'], M['LEN100'], .075)    # 長さの差からポートの影響を除いた伝搬定数
al = 8.686 * g.real                                             # [dB/m]
ac, ad = si.loss_theory(f, .38, H, ER, TAND)
FQ = (.5, 1, 2, 3, 5, 10)
table('loss.csv', ['周波数GHz', '減衰_dB/100mm', '理論_dB/100mm', '25mm_dB', '50mm_dB', '100mm_dB', '200mm_dB', '1dBになる長さ_mm', '3dBになる長さ_mm', '実効比誘電率'],
      [[q, round(al[ix(q)] * .1, 2), round((ac + ad)[ix(q)] * .1, 2)] + [round(al[ix(q)] * L * 1e-3, 2) for L in (25, 50, 100, 200)] +
       [round(1e3 / al[ix(q)]), round(3e3 / al[ix(q)]), round((g[ix(q)].imag * si.C0 / (2 * np.pi * f[ix(q)]))**2, 3)] for q in FQ])
delay = g[ix(1)].imag / (2 * np.pi * f[ix(1)]) * 1e9
print('伝搬遅延 ps/mm', round(delay, 2), ' 1GHz以上の理論との最大差 %', round(float(abs(al / (ac + ad) - 1)[f >= 1e9].max() * 100), 1))

fig, ax = plt.subplots(1, 2, figsize=(6.9, 3.0), layout='constrained')
for k, c, L, ls in zip(('LEN25', 'LEN50', 'LEN100'), ('#9DC3E6', '#2E75B6', '#1F3864'), (25, 50, 100), ('-', '--', '-.')):
    ax[0].plot(G, dB(D[k][2]), color=c, ls=ls, lw=1.8, label=f'{L} mm')
ax[0].set(xlabel='周波数 (GHz)', ylabel='透過 S21 (dB)', xlim=(0, 10.2), ylim=(-4.4, .15), title='長いほど、高周波ほど減衰する')
ax[0].legend(title='配線長', loc='lower left')
ax[1].plot(G[9:], al[9:] * .1, color='#1F3864', lw=2.2, label='openEMS')
ax[1].plot(G, (ac + ad) * .1, '--', color='#C55A11', lw=1.6, label='理論式 (合計)')
ax[1].plot(G, ad * .1, ':', color='#6B6B6B', lw=1.6, label='  誘電体損失')
ax[1].plot(G, ac * .1, '-.', color='#6B6B6B', lw=1.3, label='  導体損失')
ax[1].set(xlabel='周波数 (GHz)', ylabel='減衰 (dB / 100 mm)', xlim=(0, 10.2), ylim=(0, 4.3), title='1 GHz以上は誘電体損失が主役')
ax[1].legend(loc='upper left')
fig.savefig(f'{FIG}/fig1_length_loss.png'); plt.close(fig)

# ================================================================ 2. インピーダンス不整合
W = [('W015', .15, '#C00000', '-'), ('W025', .25, '#ED7D31', '--'), ('LEN50', .38, '#1F3864', '-'), ('W060', .6, '#2E9E8F', '--'), ('W100', 1.0, '#7F6BB3', '-.')]
Z = {k: float(si.z0_line(M[k])[ix(1)].real) for k, *_ in W}
lo = f < 3e9
table('mismatch.csv', ['線幅mm', 'Z0_openEMS_Ω', 'Z0_近似式_銅厚0_Ω', 'Z0_近似式_銅厚18um_Ω', '反射係数_%', 'S11最大_dB', '3GHzまでの最悪S21_dB', '整合線路より余分な損失_dB'],
      [[w, round(Z[k], 1), round(si.hammerstad_jensen(w, H, ER)[0], 1), round(si.hammerstad_jensen(w, H, ER, .018)[0], 1), round((Z[k] - 50) / (Z[k] + 50) * 100, 1),
        round(float(dB(D[k][1]).max()), 1), round(float(dB(D[k][2])[lo].min()), 2), round(float(-(dB(D[k][2]) + al * .05)[lo].min()), 2)] for k, w, *_ in W])
fig, ax = plt.subplots(1, 2, figsize=(6.9, 3.1), layout='constrained')
for k, w, c, ls in W:
    ax[0].plot(G, dB(D[k][1]), color=c, ls=ls, lw=1.6, label=f'{w:.2f} mm ({Z[k]:.0f} Ω)')
ax[0].set(xlabel='周波数 (GHz)', ylabel='反射 S11 (dB)', xlim=(0, 5), ylim=(-45, 0), title='50 Ωから外れるほど反射が増える')
ww = np.linspace(.12, 1.05, 80)
ax[1].plot(ww, [si.hammerstad_jensen(w, H, ER)[0] for w in ww], '--', color='#C55A11', lw=1.4, label='近似式 (銅厚0)')
ax[1].plot(ww, [si.hammerstad_jensen(w, H, ER, .018)[0] for w in ww], ':', color='#6B6B6B', lw=1.6, label='近似式 (銅厚18 µm)')
ax[1].plot([w for _, w, *_ in W], [Z[k] for k, *_ in W], 'o', color='#1F3864', ms=6, label='openEMS')
ax[1].axhline(50, color='#999', lw=.8); ax[1].text(1.05, 51, '50 Ω', ha='right', va='bottom', fontsize=8)
ax[1].set(xlabel='線幅 (mm)', ylabel='特性インピーダンス (Ω)', ylim=(20, 95), title='50 Ωになる線幅は約0.38 mm'); ax[1].legend(loc='upper right')
fig.legend(*ax[0].get_legend_handles_labels(), loc='outside lower center', ncols=5, title='線幅 (特性インピーダンス)', columnspacing=1.0, handlelength=1.8)
fig.savefig(f'{FIG}/fig2_mismatch.png'); plt.close(fig)

# ================================================================ 3. デジタル信号 (CMOS出力 20Ω → 50Ω線路 → 受端 2pF)
zc = np.full(len(f), 50.0 + 0j)


def rx(Rs, L, tr, Cl=2e-12):
    m = si.line_abcd(g, zc, L * 1e-3); Yl = 2j * np.pi * f * Cl
    return si.step_response(f, 1 / (m[:, 0, 0] + m[:, 0, 1] * Yl + Rs * (m[:, 1, 0] + m[:, 1, 1] * Yl)), tr, 12e-9)


Ls = np.array([5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 100, 125, 150]); TR = (.3e-9, .5e-9, 1e-9, 2e-9)
OV = {tr: np.array([(rx(20, L, tr)[1].max() - 1) * 100 for L in Ls]) for tr in TR}
l10 = {tr: float(np.interp(10, OV[tr], Ls)) for tr in TR}
table('overshoot.csv', ['立上り時間ns'] + [f'{L}mm_%' for L in Ls] + ['10%になる長さ_mm', '往復遅延/立上り時間'],
      [[round(tr * 1e9, 1)] + [max(0.0, round(float(v), 1)) for v in OV[tr]] + [round(l10[tr]), round(2 * l10[tr] * delay * 1e-12 / tr, 2)] for tr in TR])
print('直列30Ω追加時の最大オーバーシュート %', round(max((rx(50, L, tr)[1].max() - 1) * 100 for L in Ls for tr in TR), 1))
fig, ax = plt.subplots(1, 2, figsize=(6.9, 3.0), layout='constrained')
for L, c, ls in ((10, '#9DC3E6', '-'), (25, '#2E75B6', '--'), (100, '#1F3864', '-')):
    t, y, _ = rx(20, L, .5e-9); ax[0].plot(t * 1e9, y, color=c, ls=ls, lw=1.6, label=f'{L} mm')
t, y, _ = rx(50, 100, .5e-9); ax[0].plot(t * 1e9, y, color='#C55A11', ls='-.', lw=1.6, label='100 mm + 直列30 Ω')
ax[0].set(xlabel='時間 (ns)', ylabel='受信端電圧 (駆動電圧=1)', xlim=(-.8, 8), ylim=(-.05, 1.95), title='直列30 Ωでリンギングが消える'); ax[0].legend(loc='upper right', ncols=2, columnspacing=1)
for tr, c, m in zip(TR, ('#C00000', '#ED7D31', '#2E75B6', '#1F3864'), 'osD^'):
    ax[1].plot(Ls, OV[tr], color=c, marker=m, ms=4, lw=1.5, label=f'{tr * 1e9:g} ns')
ax[1].axhline(10, color='#999', lw=.8); ax[1].text(151, 10.6, '10 %', ha='right', fontsize=8)
ax[1].set(xlabel='配線長 (mm)', ylabel='オーバーシュート (%)', ylim=(-2, 58), title='立上りが速いほど短い配線で発生')
ax[1].legend(title='立上り時間 (10–90 %)', loc='upper left', ncols=4, columnspacing=.8, handlelength=1.4)
fig.savefig(f'{FIG}/fig3_digital.png'); plt.close(fig)

# ================================================================ 4. リターンビアの距離
VN = [('VIA_D1', 1), ('VIA_D2', 2), ('VIA_D3', 3), ('VIA_D5', 5), ('VIA_D10', 10), ('VIA_NONE', None)]
V = {n: load(n) for n, _ in VN}
extra = lambda v: -(dB(v[2]) + al * .030)                       # 30mm直線の減衰を引いた「余分な損失」
sm = lambda y, q: float(y[(f > q * 1e9 - 2.5e8) & (f < q * 1e9 + 2.5e8)].mean())
QV = (1, 2, 3, 5, 8)
table('via_distance.csv', ['GNDビア距離mm'] + [f'余分な損失_{q}GHz_dB' for q in QV] + [f'S11最大_{q}GHzまで_dB' for q in (1, 3, 5)],
      [['なし' if d is None else d] + [round(sm(extra(V[n]), q), 2) for q in QV] + [round(float(dB(V[n][1])[f <= q * 1e9].max()), 1) for q in (1, 3, 5)] for n, d in VN])
dd = np.array([1, 2, 3, 5, 10.]); lam = lambda q: si.C0 / (q * 1e9 * np.sqrt(4.24)) * 1e3; rows = []
for q in (1, 2, 3, 4, 5, 8):
    e = np.array([sm(extra(V[n]), q) for n, d in VN if d]); dm = '10以上' if e.max() <= .3 else '1未満' if e.min() > .305 else round(float(np.interp(.3, e, dd)), 1)
    rows.append([q, round(lam(q), 1), dm, '' if isinstance(dm, str) else f'λ/{lam(q) / dm:.0f}', round(sm(extra(V['VIA_NONE']), q), 2)])
table('via_limit.csv', ['周波数GHz', '基板内波長mm', '余分な損失0.3dB以下の距離mm', '波長比', 'GNDビアなしの余分な損失dB'], rows)
OPEN = [('VIA_NONE_open', 'GNDビアなし', '#C00000', '-'), ('VIA_D1_open', '信号ビア脇1 mmに1本', '#ED7D31', '--'), ('VIA_D1_open_st10', '脇1 mm + 外周10 mm間隔', '#1F3864', '-')]
OPEN = [o for o in OPEN if os.path.exists(os.path.join(SP, o[0] + '.s2p'))]
rows = []
for n, s, *_ in OPEN + [('VIA_D3_open', '信号ビア脇3 mmに1本', '', '')] * os.path.exists(os.path.join(SP, 'VIA_D3_open.s2p')):
    e = extra(load(n)); b = lambda a, z: round(float(e[(f >= a * 1e9) & (f <= z * 1e9)].max()), 2)
    p, _ = find_peaks(np.where(f > 3e8, e, 0), prominence=.3)
    rows.append([s, b(.3, 3), b(3, 6), b(6, 10), ' '.join(f'{f[i] / 1e9:.2f}GHz:{e[i]:.1f}dB' for i in p if f[i] < 7e9)])
table('via_finite_board.csv', ['構成(基板50x35mm)', '最大の余分な損失_0.3-3GHz', '3-6GHz', '6-10GHz', '7GHzまでの谷'], rows)
modes = sorted((round(si.C0 / 2 / np.sqrt(4.24) * np.hypot(m / .05, n / .035) / 1e9, 2), m, n) for m in range(5) for n in range(4) if m + n)
print('プレーン間共振の理論 GHz', [(float(a), m, n) for a, m, n in modes[:10]])
fig, ax = plt.subplots(1, 2, figsize=(6.9, 3.2), layout='constrained')
x = [1, 2, 3, 5, 10, 14]
for q, c, m in zip(QV, ('#9DC3E6', '#5B9BD5', '#2E75B6', '#1F3864', '#C55A11'), 'osD^v'):
    y = [sm(extra(V[n]), q) for n, _ in VN]
    ax[0].plot(x[:5], y[:5], color=c, marker=m, ms=5, lw=1.5, label=f'{q} GHz'); ax[0].plot(x[5], y[5], color=c, marker=m, ms=5, mfc='w', ls='')
ax[0].axhline(.3, color='#999', lw=.8); ax[0].text(12.2, .31, '0.3 dB', ha='center', va='bottom', fontsize=8)
ax[0].set_xticks(x, ['1', '2', '3', '5', '10', 'なし']); ax[0].set(xlabel='信号ビアからGNDビアまでの距離 (mm)', ylabel='余分な損失 (dB)', ylim=(0, 2.05), xlim=(0, 15), title='広い基板: 近いほど損失が小さい')
ax[0].legend(loc='upper left', ncols=3, columnspacing=.8, handlelength=1.6)
for n, s, c, ls in OPEN:
    e = extra(load(n)); k = f > 3e8; ax[1].plot(G[k], e[k], color=c, ls=ls, lw=1.4, label=s)
ax[1].set(xlabel='周波数 (GHz)', ylabel='余分な損失 (dB)', xlim=(0, 7), ylim=(0, 6.8), title='50×35 mm基板: プレーン共振が出る'); ax[1].legend(loc='upper left')
fig.savefig(f'{FIG}/fig4_via.png'); plt.close(fig)
