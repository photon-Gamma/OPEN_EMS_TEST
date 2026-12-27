# -*- coding: utf-8 -*-
"""KiCad の .kicad_pcb を直接読み込み、openEMS で Sパラメータを計算する。

  conda activate openems_conda
  python kicad2openems.py kicad/openems_test_board.kicad_pcb --list
  python kicad2openems.py kicad/openems_test_board.kicad_pcb --net LEN50 --out results/raw

- 積層 (銅厚・誘電体厚・εr・tanδ) は KiCad の「基板の積層構成」から読む
- 指定ネットの両端パッドを 50Ω ポートに置き換える
- 配線・ビア・ベタ(塗りつぶし済み)のみモデル化。部品、レジスト、銅箔粗さは含まない
- 切り出し領域の四辺は PML (=無限に広い基板)。--open-edge で有限サイズの基板にできる
pcbnew は不要 (numpy, scipy, h5py, CSXCAD, openEMS のみ)。
"""
import argparse
import json
import math
import os
import re
import shutil
import sys
import tempfile

import numpy as np

UNIT = 1e-3             # mm
SIGMA_CU = 56e6         # 銅の導電率 [S/m]
C0 = 299792458.0


# ============================================================ KiCad ファイル
def parse_sexpr(text):
    """S式を入れ子のリストにする"""
    stack, cur = [], []
    for m in re.finditer(r'"((?:[^"\\]|\\.)*)"|([()])|([^\s()"]+)', text):
        if m.group(2) == '(':
            stack.append(cur); cur = []
        elif m.group(2) == ')':
            done = cur; cur = stack.pop(); cur.append(done)
        else:
            cur.append(m.group(1) if m.group(1) is not None else (m.group(3) or ''))
    return cur[0]


def childs(node, key):
    return [c for c in node if isinstance(c, list) and c and c[0] == key]


def child(node, key, default=None):
    c = childs(node, key)
    return c[0] if c else default


def nums(node):
    return [float(v) for v in node[1:] if isinstance(v, str) and re.match(r'^-?[\d.]', v)]


class Board:
    """必要な要素だけを読む。座標は [mm]、yは上向きに反転する"""

    def __init__(self, path):
        with open(path, encoding='utf-8') as f:
            root = parse_sexpr(f.read())
        self.names = {n[1]: n[2] for n in childs(root, 'net') if len(n) > 2}
        self._read_stackup(root)
        self.tracks, self.vias, self.pads, self.fills = [], [], [], []
        for s in childs(root, 'segment'):
            a, b = nums(child(s, 'start')), nums(child(s, 'end'))
            self.tracks.append(dict(net=self._net(s), layer=child(s, 'layer')[1],
                                    w=nums(child(s, 'width'))[0], p=[(a[0], -a[1]), (b[0], -b[1])]))
        for s in childs(root, 'arc'):
            pts = self._arc([nums(child(s, k)) for k in ('start', 'mid', 'end')])
            for a, b in zip(pts, pts[1:]):
                self.tracks.append(dict(net=self._net(s), layer=child(s, 'layer')[1],
                                        w=nums(child(s, 'width'))[0], p=[(a[0], -a[1]), (b[0], -b[1])]))
        for v in childs(root, 'via'):
            x, y = nums(child(v, 'at'))[:2]
            self.vias.append(dict(net=self._net(v), x=x, y=-y, d=nums(child(v, 'size'))[0],
                                  drill=nums(child(v, 'drill'))[0], layers=child(v, 'layers')[1:3]))
        for f in childs(root, 'footprint'):
            fx, fy, *r = nums(child(f, 'at')); rot = math.radians(r[0]) if r else 0.0
            ref = next((t[2] for t in childs(f, 'fp_text') if t[1] == 'reference'), None) or \
                next((t[2] for t in childs(f, 'property') if t[1] == 'Reference'), '?')
            for p in childs(f, 'pad'):
                if child(p, 'net') is None:
                    continue
                px, py = nums(child(p, 'at'))[:2]
                x = fx + px * math.cos(rot) + py * math.sin(rot)
                y = fy - px * math.sin(rot) + py * math.cos(rot)
                cu = [l for l in child(p, 'layers')[1:] if l.endswith('.Cu')]
                self.pads.append(dict(net=self._net(p), ref=ref, num=p[1], x=x, y=-y,
                                      layer='F.Cu' if cu and cu[0] == '*.Cu' else (cu[0] if cu else None)))
        for z in childs(root, 'zone'):
            for fp in childs(z, 'filled_polygon'):
                lay = child(fp, 'layer') or child(z, 'layer')
                pts = [nums(q) for q in childs(child(fp, 'pts'), 'xy')]
                self.fills.append(dict(net=self._net(z), layer=lay[1], pts=[(a, -b) for a, b in pts]))

    def _net(self, node):
        n = child(node, 'net')          # KiCad 9以前は番号、10以降はネット名
        if n is None:
            return ''
        return self.names.get(n[1], n[-1])

    @staticmethod
    def _arc(p, step=math.radians(10)):
        (ax, ay), (bx, by), (cx, cy) = p
        d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
        ux = ((ax**2 + ay**2) * (by - cy) + (bx**2 + by**2) * (cy - ay) + (cx**2 + cy**2) * (ay - by)) / d
        uy = ((ax**2 + ay**2) * (cx - bx) + (bx**2 + by**2) * (ax - cx) + (cx**2 + cy**2) * (bx - ax)) / d
        r = math.hypot(ax - ux, ay - uy)
        a0, am, a1 = (math.atan2(y - uy, x - ux) for x, y in p)
        ccw = (am - a0) % (2 * math.pi) < (a1 - a0) % (2 * math.pi)
        sweep = (a1 - a0) % (2 * math.pi) if ccw else -((a0 - a1) % (2 * math.pi))
        n = max(2, int(abs(sweep) / step) + 1)
        return [(ux + r * math.cos(a0 + sweep * i / n), uy + r * math.sin(a0 + sweep * i / n)) for i in range(n + 1)]

    def _read_stackup(self, root):
        st = child(child(root, 'setup'), 'stackup')
        if st is None:
            sys.exit('積層情報がありません。KiCadの[基板の設定]→[物理的な積層]を開き、OKを押して保存してください。')
        self.copper, self.diel, z = [], [], 0.0     # 上から下へ。銅は厚み0の面として扱う
        for l in childs(st, 'layer'):
            typ = child(l, 'type')[1]
            t = child(l, 'thickness'); t = nums(t)[0] if t else 0.0
            if typ == 'copper':
                self.copper.append(dict(name=l[1], z=z, t=t))
            elif typ in ('core', 'prepreg'):
                self.diel.append(dict(name=l[1], z1=z, z0=z - t, er=nums(child(l, 'epsilon_r'))[0],
                                      tand=nums(child(l, 'loss_tangent'))[0]))
                z -= t
        self.z = {c['name']: c['z'] for c in self.copper}


# ============================================================ 誘電体 (広帯域で tanδ ほぼ一定)
def debye_fit(er, tand, f0=1e9, fmin=1e8, fmax=1.2e10, npole=5):
    """f0で er, 帯域内で tanδ がほぼ一定になる多項Debyeモデルを最小二乗で求める"""
    from scipy.optimize import nnls
    fp = np.logspace(math.log10(fmin / 3), math.log10(fmax * 3), npole)
    tau = 1 / (2 * np.pi * fp)
    f = np.logspace(math.log10(fmin), math.log10(fmax), 60)
    w = 2 * np.pi * f[:, None]
    re = 1 / (1 + (w * tau)**2); im = w * tau * re
    w0 = 2 * np.pi * f0; re0 = 1 / (1 + (w0 * tau)**2)
    # ε'' = tanδ ε'  かつ  ε'(f0) = er  → 未知数は Δε だけ
    A = im - tand * (re - re0)
    d, _ = nnls(A, np.full(len(f), tand * er))
    return er - float(re0 @ d), d, tau


def debye_eps(eps_inf, d, tau, f):
    w = 2j * np.pi * np.asarray(f)[:, None]
    return eps_inf + (d / (1 + w * tau)).sum(1)


# ============================================================ モデル
def build_mesh_axis(lo, hi, hints, max_res, ratio=1.4):
    """hints=[(座標, 局所解像度)] を固定線にして、滑らかな格子線を作る"""
    from CSXCAD.SmoothMeshLines import SmoothMeshLines
    pts = []
    for c, r in sorted(hints, key=lambda h: h[1]):          # 細かい指定を優先
        if lo < c < hi and all(abs(c - q) > 0.55 * min(r, s) for q, s in pts):
            pts.append((c, r))
    pts = sorted(pts + [(lo, max_res), (hi, max_res)])
    fixed = [p[0] for p in pts]
    return np.unique(np.round(SmoothMeshLines(fixed, max_res, ratio), 6))


def edge_hints(lo, hi, res):
    """金属端の1/3ルール: 端の内側1/3・外側2/3に格子線を置く"""
    return [(lo - 2 / 3 * res, res), (lo + res / 3, res), (hi - res / 3, res), (hi + 2 / 3 * res, res),
            ((lo + hi) / 2, res)]


def seg_polygon(p, w, caps):
    (x0, y0), (x1, y1) = p
    a = math.atan2(y1 - y0, x1 - x0)
    out = []
    for (cx, cy), s in (((x1, y1), a - math.pi / 2), ((x0, y0), a + math.pi / 2)):
        n = 8 if caps else 1
        out += [(cx + w / 2 * math.cos(s + math.pi * i / n), cy + w / 2 * math.sin(s + math.pi * i / n))
                for i in range(n + 1)]
    return out


def zero_width_slits(pts, eps=1e-3):
    """KiCadは穴のあるベタを、幅0の切れ目で外周とつないだ1つの多角形として保存する。
    そのまま渡すと切れ目上の格子線が「導体なし」になりGNDが分断されるため、切れ目の線分を返す。"""
    from matplotlib.path import Path
    p = np.asarray(pts); path = Path(p); out = []
    for a, c in zip(p, np.roll(p, -1, 0)):
        L = math.hypot(*(c - a))
        if L < 1e-6:
            continue
        n = np.array([a[1] - c[1], c[0] - a[0]]) / L * eps
        if path.contains_point((a + c) / 2 + n) and path.contains_point((a + c) / 2 - n):
            out.append((a, c, n))
    return out


def set_core(board, h):
    """L2-L3間の誘電体の厚さを h [mm] に変える (下の層はその分だけ上へ動かす)"""
    up, lo = board.copper[1]['z'], board.copper[2]['z']
    s = h - (up - lo)
    for c in board.copper[2:]:
        c['z'] = round(c['z'] - s, 6)
    for d in board.diel:
        if d['z1'] <= lo + 1e-9:
            d['z1'] = round(d['z1'] - s, 6)
        if d['z0'] <= lo + 1e-9:
            d['z0'] = round(d['z0'] - s, 6)
    board.z = {c['name']: c['z'] for c in board.copper}


def add_antipad(pts, v, dy):
    """信号ビア v の周りにあるベタの穴を、+y方向へ dy ずらした位置にも開ける。
    KiCadの形式と同じく、元の穴と幅0の切れ目でつなぐ (切れ目は後で導体で埋める)"""
    p = [tuple(q) for q in pts]; c = np.array([v['x'], v['y']])
    k = [i for i, q in enumerate(p) if math.dist(q, c) < v['d']]        # 元の穴の頂点
    if not k:
        sys.exit('信号ビアの周りにベタの穴が見つかりません')
    hole = []
    for i in range(k[0], k[-1] + 1):
        if i in k and (not hole or math.dist(p[i], hole[-1]) > 1e-6):
            hole.append(p[i])
    if math.dist(hole[0], hole[-1]) < 1e-6:
        hole.pop()
    top = max(k, key=lambda i: p[i][1])
    j = min(range(len(hole)), key=lambda i: hole[i][1])                 # 新しい穴の、元の穴に近い側
    new = [(x, y + dy) for x, y in hole[j:] + hole[:j + 1]]
    return p[:top + 1] + new + p[top:]


def simulate(board, net, out, gnd='GND', f_max=10e9, margin=10.0, layers=None, open_edge=None,
             refine=1.0, end_db=1e-5, dump=None, threads=0, stitch=None, section=False, no_gnd_via=False, gnd_ring=None,
             bounce=False, victim=None, decap=None, tag=''):
    from CSXCAD import ContinuousStructure, CSProperties
    from openEMS import openEMS

    pads = [p for p in board.pads if p['net'] == net]
    if len(pads) != 2:
        sys.exit(f'{net}: パッドが{len(pads)}個あります。2個(始点と終点)のネットだけに対応しています。')
    tracks = [t for t in board.tracks if t['net'] == net]
    vias = [v for v in board.vias if v['net'] == net]
    pads.sort(key=lambda p: (p['x'], p['y']))
    v_sig = list(vias)
    if victim:              # 同じ形の「動いていない配線」を +y方向へ victim [mm] 離して置く (両端50Ω、ポート3と4)
        if open_edge or len(vias) != 1:
            sys.exit('--victim は、信号ビアが1本の配線で、--open-edge なしのときだけ使えます')
        pads += [dict(p, y=p['y'] + victim) for p in pads]
        tracks += [dict(t, p=[(x, y + victim) for x, y in t['p']]) for t in tracks]
        vias += [dict(v, y=v['y'] + victim) for v in vias]
    xs = [q[0] for t in tracks for q in t['p']]; ys = [q[1] for t in tracks for q in t['p']]
    # 近傍のGNDビアを含むように領域を決める
    reach = 12.0
    near = [v for v in board.vias if v['net'] == gnd and
            min(math.hypot(v['x'] - s['x'], v['y'] - s['y']) for s in v_sig or [dict(x=1e9, y=1e9)]) < reach]
    if gnd_ring:            # KiCadのGNDビアの代わりに、信号ビアの周りへ N本 を距離D[mm]で置く (信号ビアは1本のネットのみ)
        n_g, d_g = int(gnd_ring[0]), gnd_ring[1]; v0 = vias[0]
        # 配線(±x方向)を避ける向き: 1本=下, 2本=上下, 4本=斜め45度
        ang = {1: [-90], 2: [-90, 90], 4: [45, 135, 225, 315]}[n_g]
        near = [dict(v0, net=gnd, x=v0['x'] + d_g * math.cos(math.radians(a)), y=v0['y'] + d_g * math.sin(math.radians(a))) for a in ang]
    if victim and not no_gnd_via:
        near += [dict(v, y=v['y'] + victim) for v in near]
    xs2, ys2 = xs + [v['x'] for v in near], ys + [v['y'] for v in near]
    x0, x1, y0, y1 = min(xs2) - margin, max(xs2) + margin, min(ys2) - margin, max(ys2) + margin
    pad_edge = 0.0
    if open_edge:           # 配線中心から基板端までの距離 (x-, x+, y-, y+) + 外側の空気10mm (うちPML約6mm)
        cx, cy, pad_edge = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, 10.0
        x0, x1 = cx - open_edge[0] - pad_edge, cx + open_edge[1] + pad_edge
        y0, y1 = cy - open_edge[2] - pad_edge, cy + open_edge[3] + pad_edge

    if open_edge:           # 指定した基板がKiCadのベタからはみ出していないか確認
        for z in (z for z in board.fills if z['net'] == gnd):
            q = np.array(z['pts'])
            if q[:, 0].min() > x0 + pad_edge + 1e-3 or q[:, 0].max() < x1 - pad_edge - 1e-3 or \
                    q[:, 1].min() > y0 + pad_edge + 1e-3 or q[:, 1].max() < y1 - pad_edge - 1e-3:
                sys.exit(f'{net}: --open-edge の範囲が {z["layer"]} のベタからはみ出しています')
    names = [c['name'] for c in board.copper]
    if layers is None:      # 層を移らない配線は、隣のベタ層までで打ち切る
        used = sorted({names.index(t['layer']) for t in tracks})
        layers = names if vias else names[used[0]:used[0] + 2] if used[0] == 0 else names[used[0] - 1:used[0] + 1]
    zt, zb = board.z[layers[0]], board.z[layers[-1]]
    full = len(layers) == len(names)

    er_max = max(d['er'] for d in board.diel)
    max_res = C0 / f_max / math.sqrt(er_max) / UNIT / 20 / refine
    fdtd = openEMS(NrTS=2000000, EndCriteria=end_db)
    if open_edge:           # 浮いたベタに直流の電荷が残らないよう、直流を含まないパルスにする (200MHz以上で有効)
        fdtd.SetGaussExcite((f_max + 1e8) / 2, (f_max - 1e8) / 2)
    else:
        fdtd.SetGaussExcite(0, f_max)
    fdtd.SetBoundaryCond(['PML_8'] * 4 + (['MUR', 'MUR'] if full else ['PEC', 'MUR']))
    csx = ContinuousStructure(); fdtd.SetCSX(csx)
    grid = csx.GetGrid(); grid.SetDeltaUnit(UNIT)

    # ---- 格子
    hx, hy = [], []
    for t in tracks:
        (ax, ay), (bx, by) = t['p']
        r = max(0.04, t['w'] / 6) / refine
        if abs(ay - by) < 1e-6:
            hy += edge_hints(ay - t['w'] / 2, ay + t['w'] / 2, r)
        elif abs(ax - bx) < 1e-6:
            hx += edge_hints(ax - t['w'] / 2, ax + t['w'] / 2, r)
        else:               # 斜め配線は階段近似になるため、一様に細かくする
            for h, a, b in ((hx, ax, bx), (hy, ay, by)):
                h += [(v, 2 * r) for v in np.arange(min(a, b), max(a, b), 2 * r)]
    for v in vias + near:
        # 外周(半径)と格子線が重なると、丸め誤差で金属の内外判定が場所ごとに変わる。必ずずらして置く
        r = v['drill'] / 2; s = v['d'] / 2; q = v['drill'] / 3 / refine
        for h, c in ((hx, v['x']), (hy, v['y'])):
            h += [(c, .9 * q), (c - 2 / 3 * r, .9 * q), (c + 2 / 3 * r, .9 * q)]       # ビア本体の線を優先
            h += [(c + sg * k, q) for k in (4 / 3 * r, s + .07, s + .27) for sg in (-1, 1)]
    # 有限基板の外周(端から1mm内側)に、間隔 stitch [mm] で仮想のGNDビアを追加する。
    # 格子線1本の細い導線で表す (周囲の格子が約0.7mmのとき、実効半径は約0.15mmでドリル径0.3mmに相当)
    ring = []
    if open_edge and stitch:
        ex0, ex1, ey0, ey1 = x0 + pad_edge + 1, x1 - pad_edge - 1, y0 + pad_edge + 1, y1 - pad_edge - 1
        gx = np.linspace(ex0, ex1, int(round((ex1 - ex0) / stitch)) + 1); gy = np.linspace(ey0, ey1, int(round((ey1 - ey0) / stitch)) + 1)
        ring = [(x, y) for x in gx for y in (ey0, ey1)] + [(x, y) for x in (ex0, ex1) for y in gy[1:-1]]
        hx += [(v, max_res) for v in gx]; hy += [(v, max_res) for v in gy]
    for p in pads:
        hx.append((p['x'], 0.1)); hy.append((p['y'], 0.1))
    grid.AddLine('x', build_mesh_axis(x0, x1, hx, max_res))
    grid.AddLine('y', build_mesh_axis(y0, y1, hy, max_res))
    zl = []
    for d in board.diel:
        if d['z1'] <= zt + 1e-9 and d['z0'] >= zb - 1e-9:
            n = max(4, int(math.ceil((d['z1'] - d['z0']) / 0.14))) if d['z1'] - d['z0'] > .5 else 4
            zl += list(np.linspace(d['z0'], d['z1'], int(round(n * refine)) + 1))
    air = 5.0
    zl += [zt + .06, zt + air, (zb - .06) if full else (zb - .1)]
    if full:
        zl += [zb - air]
    from CSXCAD.SmoothMeshLines import SmoothMeshLines
    grid.AddLine('z', SmoothMeshLines(np.unique(np.round(zl, 6)), max_res, 1.4))

    # ---- 材料
    bx = (x0 + pad_edge, x1 - pad_edge, y0 + pad_edge, y1 - pad_edge)
    for i, d in enumerate(board.diel):
        if d['z1'] > zt + 1e-9 or d['z0'] < zb - 1e-9:
            if not (d['z1'] <= zb + 1e-9 and not full and abs(d['z1'] - zb) < 1e-9):
                continue
        ei, de, tau = debye_fit(d['er'], d['tand'], fmax=1.2 * f_max)
        keep = de > 1e-6
        m = CSProperties.CSPropDebyeMaterial(csx.GetParameterSet(), order=int(keep.sum()), epsilon=ei)
        m.SetName(f'diel{i}')
        for k, (a, t) in enumerate(zip(de[keep], tau[keep])):
            m.SetDispersiveMaterialProperty(k, eps_delta=float(a), eps_relax=float(t))
        csx.AddProperty(m)
        m.AddBox([bx[0], bx[2], d['z0']], [bx[1], bx[3], d['z1']], priority=1)

    sheet = {}
    for c in board.copper:
        if c['name'] in layers:
            sheet[c['name']] = csx.AddConductingSheet('Cu_' + c['name'].replace('.', '_'),
                                                      conductivity=SIGMA_CU, thickness=c['t'] * UNIT)
    for f in board.fills:
        if f['net'] == gnd and f['layer'] in sheet:
            pts = f['pts']
            if victim and names[0] != f['layer'] != names[-1]:
                pts = add_antipad(pts, v_sig[0], victim)
            p = np.array(pts).T.copy()
            # 基板の外形より切り出し領域が広い場合は、ベタを領域端まで延長する (無限平面)
            lim = [(p[0].min(), p[0].max()), (p[1].min(), p[1].max())]
            if open_edge:
                p[0] = np.clip(p[0], bx[0], bx[1]); p[1] = np.clip(p[1], bx[2], bx[3])
            else:
                for a, (lo, hi), (rl, rh) in ((0, lim[0], (x0, x1)), (1, lim[1], (y0, y1))):
                    p[a][p[a] < lo + 1e-3] = min(lo, rl - 1); p[a][p[a] > hi - 1e-3] = max(hi, rh + 1)
            sheet[f['layer']].AddPolygon(p, 'z', board.z[f['layer']], priority=10)
            for u, v, n in zero_width_slits(p.T):       # 切れ目を幅20umの導体で埋める
                if max(u[0], v[0]) < x0 or min(u[0], v[0]) > x1 or max(u[1], v[1]) < y0 or min(u[1], v[1]) > y1:
                    continue                            # 解析領域の外
                sheet[f['layer']].AddPolygon(np.array([u + 10 * n, v + 10 * n, v - 10 * n, u - 10 * n]).T,
                                             'z', board.z[f['layer']], priority=10)
    for t in tracks:
        z = board.z[t['layer']]; (ax, ay), (bx_, by) = t['p']; w = t['w']
        if abs(ay - by) < 1e-6:
            sheet[t['layer']].AddBox([min(ax, bx_), ay - w / 2, z], [max(ax, bx_), ay + w / 2, z], priority=20)
        elif abs(ax - bx_) < 1e-6:
            sheet[t['layer']].AddBox([ax - w / 2, min(ay, by), z], [ax + w / 2, max(ay, by), z], priority=20)
        ends = [q for q in t['p'] if not any(math.hypot(q[0] - p['x'], q[1] - p['y']) < 1e-3 for p in pads)]
        if abs(ay - by) > 1e-6 and abs(ax - bx_) > 1e-6 or len(ends) == 2:
            sheet[t['layer']].AddPolygon(np.array(seg_polygon(t['p'], w, True)).T, 'z', z, priority=20)
    via_m = csx.AddMetal('via')
    for v in vias + ([] if no_gnd_via else near):     # 比較用に、格子は同じままGNDビアだけ外せる
        a, b = board.z[v['layers'][0]], board.z[v['layers'][1]]
        if decap and v['net'] == gnd:   # GNDビアの代わりに、L2-L3間の中央の格子2つ分を L と C にする
            # (直列型の素子 LEtype=1 に L を入れると計算が発散したため、普通の素子を別々の格子に置いて直列にする)
            Z = np.array(grid.GetLines('z')); zm = (board.z[names[1]] + board.z[names[2]]) / 2
            i = int(np.argmin(abs(Z - zm))); g0, gm, g1 = Z[i - 1], Z[i], Z[i + 1]; lo, hi = min(a, b), max(a, b); q = v['drill'] / 2
            via_m.AddCylinder([v['x'], v['y'], lo], [v['x'], v['y'], g0], q, priority=30)
            via_m.AddCylinder([v['x'], v['y'], g1], [v['x'], v['y'], hi], q, priority=30)
            for n_, z0, z1, kw in (('decap_L', g0, gm, dict(LEtype=0, L=decap[0] * 1e-9)), ('decap_C', gm, g1, dict(LEtype=0, C=decap[1] * 1e-9))):
                csx.AddLumpedElement(n_, ny='z', caps=True, **kw).AddBox([v['x'] - q, v['y'] - q, z0], [v['x'] + q, v['y'] + q, z1], priority=40)
        else:
            via_m.AddCylinder([v['x'], v['y'], a], [v['x'], v['y'], b], v['drill'] / 2, priority=30)
        for l in (v['layers']):         # 外層ランド (内層ランドは製造時に除去される想定)
            if l in sheet:
                ang = np.linspace(0, 2 * np.pi, 25)[:-1]
                sheet[l].AddPolygon(np.array([v['x'] + v['d'] / 2 * np.cos(ang), v['y'] + v['d'] / 2 * np.sin(ang)]),
                                    'z', board.z[l], priority=20)

    if ring:
        X, Y = (np.array(grid.GetLines(a)) for a in 'xy')
        for x, y in ring:
            x, y = X[abs(X - x).argmin()], Y[abs(Y - y).argmin()]
            via_m.AddBox([x, y, zb], [x, y, zt], priority=30)
        print(f'  外周GNDビア {len(ring)}本', flush=True)

    # ---- ポート: 信号層と、隣のベタ層の間に50Ω
    ports = []
    for i, p in enumerate(pads):
        k = names.index(p['layer'])
        zg = board.z[names[k + 1] if k == 0 else names[k - 1]]
        t = min(tracks, key=lambda t: min(math.hypot(q[0] - p['x'], q[1] - p['y']) for q in t['p']) + 1e3 * (t['layer'] != p['layer']))
        horiz = abs(t['p'][0][0] - t['p'][1][0]) >= abs(t['p'][0][1] - t['p'][1][1])
        ex, ey = (0, t['w'] / 2) if horiz else (t['w'] / 2, 0)
        ports.append(fdtd.AddLumpedPort(i + 1, 50, [p['x'] - ex, p['y'] - ey, zg], [p['x'] + ex, p['y'] + ey, board.z[p['layer']]],
                                        'z', excite=1.0 if i == 0 else 0, priority=50))
    probes = {}
    if bounce:              # L2-L3間の電圧。GNDビアと反対側 (+y) へ、信号ビアから離れる順に記録する
        X, Y = (np.array(grid.GetLines(a)) for a in 'xy'); v0 = v_sig[0]
        zs = board.z[names[1]], board.z[names[2]]
        for d in (0.55, 1, 2, 3, 5, 8):
            if (victim and d > victim - 1) or v0['y'] + d > (y1 - 7 if not open_edge else bx[3] - .5):
                continue
            j = int(np.searchsorted(Y, v0['y'] + d - 1e-6)); i = abs(X - v0['x']).argmin()
            name = f'vb_{len(probes)}'; probes[name] = round(float(Y[j] - v0['y']), 4)
            csx.AddProbe(name, p_type=0).AddBox([X[i], Y[j], zs[1]], [X[i], Y[j], zs[0]])
    if dump:
        dz, sub = dump
        fdtd.SetOverSampling(3)
        dm = csx.AddDump('Et', dump_type=0, file_type=1, dump_mode=2, sub_sampling=sub)
        dm.AddBox([x0, y0, dz], [x1, y1, dz])
    if section:             # 縦の断面: 配線に沿った面 (xz) と、信号ビアを通り配線に直交する面 (yz)
        fdtd.SetOverSampling(3)
        c = vias[0] if vias else dict(x=(min(xs) + max(xs)) / 2, y=(min(ys) + max(ys)) / 2)
        z0, z1 = zb - 1.0, zt + 1.0
        for name, a, b in (('Exz', [x0, c['y'], z0], [x1, c['y'], z1]), ('Eyz', [c['x'], y0, z0], [c['x'], y1, z1])):
            csx.AddDump(name, dump_type=0, file_type=1, dump_mode=2).AddBox(a, b)

    dest = os.path.abspath(os.path.join(out, net + ('_open' if open_edge else '') + ('_nogv' if no_gnd_via else '') + (f'_g{int(gnd_ring[0])}d{gnd_ring[1]:g}' if gnd_ring else '') + (f'_st{stitch:g}' if ring else '') + tag + ('' if refine == 1 else f'_r{refine:g}')))
    # OneDrive等の同期フォルダへ直接書くと、同期が割り込んで出力が途中で切れることがある。
    # 計算はローカルの一時フォルダで行い、終わってから dest へコピーする
    sim = tempfile.mkdtemp(prefix='openems_')
    csx.Write2XML(os.path.join(sim, 'model.xml'))
    n = [grid.GetQtyLines(a) for a in 'xyz']
    print(f'[{net}] 層={layers} 格子={n} ({np.prod(n) / 1e6:.2f}M) 領域x{x0:.1f}..{x1:.1f} y{y0:.1f}..{y1:.1f}', flush=True)
    cwd = os.getcwd()
    fdtd.Run(sim, cleanup=False, verbose=0, **(dict(numThreads=threads) if threads else {}))
    os.chdir(cwd)           # Run() は作業フォルダを sim に移したままにする

    f = np.linspace(10e6, f_max, 1000)
    lines = {}
    for name in sorted(os.listdir(sim)):
        if name.startswith('port_'):
            with open(os.path.join(sim, name)) as h:
                lines[name] = sum(1 for v in h if v.strip() and not v.startswith('%'))
    if len(set(lines.values())) != 1:
        sys.exit(f'{net}: ポートの記録が途中で切れています {lines}\n  出力フォルダ: {sim}')
    for p in ports:
        p.CalcPort(sim, f, ref_impedance=50)
    s11 = ports[0].uf_ref / ports[0].uf_inc; s21 = ports[1].uf_ref / ports[0].uf_inc
    base = os.path.join(sim, 'sparam')
    inc = ports[0].uf_inc
    if victim:              # 動いていない配線の両端に出る電圧 (信号1Vあたり)
        np.savetxt(os.path.join(sim, 'victim.csv'), np.c_[f, (ports[2].uf_ref / inc).view(float).reshape(-1, 2), (ports[3].uf_ref / inc).view(float).reshape(-1, 2)],
                   delimiter=',', comments='', header='freq_Hz,S31_re,S31_im,S41_re,S41_im')
    if probes:              # L2-L3間の電圧 (信号1Vあたり)。列は信号ビアからの距離の順
        col, head = [f], ['freq_Hz']
        for name, d in probes.items():
            q = np.loadtxt(os.path.join(sim, name), comments='%')
            h = (np.exp(-2j * np.pi * np.outer(f, q[:, 0])) @ q[:, 1]) * (q[1, 0] - q[0, 0]) * 2 / inc
            col += [h.real, h.imag]; head += [f'V_{d}mm_re', f'V_{d}mm_im']
        np.savetxt(os.path.join(sim, 'bounce.csv'), np.array(col).T, delimiter=',', comments='', header=','.join(head))
    with open(base + '.s2p', 'w') as g:         # 左右対称の構造として S22=S11, S12=S21
        g.write(f'! {net} openEMS; S22=S11, S12=S21 assumed (symmetric structure)\n# Hz S RI R 50\n')
        for q, a, b in zip(f, s11, s21):
            g.write(f'{q:.6e} {a.real:.8f} {a.imag:.8f} {b.real:.8f} {b.imag:.8f} {b.real:.8f} {b.imag:.8f} {a.real:.8f} {a.imag:.8f}\n')
    length = sum(math.dist(*t['p']) for t in tracks)
    json.dump(dict(net=net, length_mm=length, width_mm=tracks[0]['w'], cells=[int(v) for v in n],
                   gnd_via_mm=[round(math.hypot(v['x'] - vias[0]['x'], v['y'] - vias[0]['y']), 3) for v in near] if vias else []),
              open(os.path.join(sim, 'info.json'), 'w'))
    for q in (1e9, 3e9, 5e9):
        i = np.argmin(abs(f - q))
        print(f'  {q / 1e9:.0f} GHz  S11 {20 * np.log10(abs(s11[i])):7.2f} dB   S21 {20 * np.log10(abs(s21[i])):7.3f} dB', flush=True)
    shutil.copytree(sim, dest, dirs_exist_ok=True)
    shutil.rmtree(sim, ignore_errors=True)
    print(f'  保存先: {dest}', flush=True)
    return dest


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('pcb'); a.add_argument('--net', nargs='*', default=[]); a.add_argument('--list', action='store_true')
    a.add_argument('--gnd', default='GND'); a.add_argument('--out', default='results/raw')
    a.add_argument('--fmax', type=float, default=10e9, help='解析上限周波数 [Hz]')
    a.add_argument('--open-edge', type=float, nargs=4, metavar=('XL', 'XR', 'YD', 'YU'),
                   help='四辺を基板端(開放)にする。配線中心から基板端までの距離[mm] (左 右 下 上)')
    a.add_argument('--stitch', type=float, help='--open-edge と併用: 基板外周にGNDビアをこの間隔[mm]で追加する')
    a.add_argument('--margin', type=float, default=10.0, help='配線から解析領域の端までの距離 [mm] (外側約6mmはPML)')
    a.add_argument('--refine', type=float, default=1.0, help='格子の細かさの倍率 (収束確認用)')
    a.add_argument('--dump-z', type=float, help='この高さ[mm] (L1=0, 下が負) の電界を時間領域で保存')
    a.add_argument('--end', type=float, default=1e-5, help='終了判定 (残留エネルギー比)')
    a.add_argument('--section', action='store_true', help='縦の断面 (配線に沿った面と、直交する面) の電界を保存')
    a.add_argument('--no-gnd-via', action='store_true', help='比較用: 信号ビア周辺のGNDビアを取り除いて計算')
    a.add_argument('--gnd-ring', type=float, nargs=2, metavar=('N', 'D'), help='信号ビアの周りに置くGNDビアの本数(1,2,4)と距離[mm]。KiCadのGNDビアは無視する')
    a.add_argument('--bounce', action='store_true', help='グラウンドバウンス(L2-L3間の電圧)を記録する')
    a.add_argument('--victim', type=float, metavar='D', help='同じ形の動いていない配線を、D[mm]離して並べる')
    a.add_argument('--core', type=float, metavar='H', help='L2-L3間の誘電体の厚さを H[mm] に変える')
    a.add_argument('--decap', type=float, nargs=2, metavar=('L', 'C'), help='GNDビアの代わりにコンデンサを置く。L[nH] と C[nF] の直列')
    a.add_argument('--threads', type=int, default=0)
    o = a.parse_args()
    b = Board(o.pcb)
    tag = ''
    if o.core:
        set_core(b, o.core); tag += f'_core{o.core:g}'
    if o.decap:
        tag += f'_cap{o.decap[0]:g}n'
    if o.victim:
        tag += f'_v{o.victim:g}'
    if o.bounce:
        tag += '_gb'
    if o.list or not o.net:
        print('積層:')
        for c in b.copper:
            print(f"  {c['name']:8s} z={c['z']:7.3f} mm  t={c['t'] * 1000:.0f} um")
        for d in b.diel:
            print(f"  {d['name']:14s} h={d['z1'] - d['z0']:.3f} mm  er={d['er']}  tand={d['tand']}")
        for n in sorted({p['net'] for p in b.pads}):
            ps = [p['ref'] for p in b.pads if p['net'] == n]
            L = sum(math.dist(*t['p']) for t in b.tracks if t['net'] == n)
            print(f'  net {n:10s} 配線長 {L:6.1f} mm  パッド {ps}')
        return
    for n in o.net:
        simulate(b, n, o.out, gnd=o.gnd, f_max=o.fmax, open_edge=o.open_edge, margin=o.margin, stitch=o.stitch, section=o.section, no_gnd_via=o.no_gnd_via, gnd_ring=o.gnd_ring, refine=o.refine, threads=o.threads, end_db=o.end,
                 bounce=o.bounce, victim=o.victim, decap=o.decap, tag=tag,
                 dump=(o.dump_z, [2, 2, 1]) if o.dump_z is not None else None)
    sys.stdout.flush()


if __name__ == '__main__':
    main()
