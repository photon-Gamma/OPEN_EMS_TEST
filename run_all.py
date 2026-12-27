# -*- coding: utf-8 -*-
"""検証資料の結果をすべて計算し、図・表・動画を作り直す。
  python run_all.py             すべて実行する (計算済みのケースは飛ばす。途中で止めても続きから再開できる)
  python run_all.py --list      実行するコマンドを表示する (計算はしない)
  python run_all.py --figures   計算はせず、今ある結果から図・表・動画だけを作り直す
results/sparam/, results/*.csv, figures/ は上書きされる。計算をやり直すケースは results/raw/ の該当フォルダを消しておく。
"""
import os
import shutil
import subprocess
import sys
import time

os.chdir(os.path.dirname(os.path.abspath(__file__)))
BOARD = 'kicad/openems_test_board.kicad_pcb'
RAW, SP = 'results/raw', 'results/sparam'
E4 = '--end 1e-4'
S1, S2 = '--open-edge 20 30 15 20 ' + E4, '--open-edge 30 20 15 20 ' + E4      # 50x35mm基板
FLD = '--dump-z -0.747 --section'                       # 図5〜7と動画に使う電界を保存する
Z, ZS = ('Et',), ('Et', 'Exz', 'Eyz')
# (章, results/raw/ の保存先, オプション, 必要な追加データ, results/sparam/ での名前。''はコピーしない)
CASES = [(1, 'LEN25', '--net LEN25', (), None), (1, 'LEN50', '--net LEN50', (), None), (1, 'LEN100', '--net LEN100 --dump-z -0.1', Z, None)]
CASES += [(2, n, f'--net {n}', (), None) for n in ('W015', 'W025', 'W060', 'W100')]
CASES += [(3, n, f'--net {n} {E4}', (), None) for n in ('VIA_D1', 'VIA_D2', 'VIA_D3', 'VIA_D5', 'VIA_D10', 'VIA_NONE')]
CASES += [(3, 'VIA_D1_g2d1', f'--net VIA_D1 --gnd-ring 2 1 {E4}', (), None), (3, 'VIA_D1_g4d1', f'--net VIA_D1 --gnd-ring 4 1 {E4}', (), None),
          (3, 'VIA_NONE_open', f'--net VIA_NONE {S2}', (), None), (3, 'VIA_D3_open', f'--net VIA_D3 {S2}', (), None),
          (3, 'VIA_D1_open', f'--net VIA_D1 {S1} {FLD}', ZS, None), (3, 'VIA_D1_open_nogv', f'--net VIA_D1 {S1} --no-gnd-via {FLD}', ZS, None),
          (3, 'VIA_D1_open_st10', f'--net VIA_D1 {S1} --stitch 10', (), None), (3, 'VIA_D1_open_g2d1', f'--net VIA_D1 {S1} --gnd-ring 2 1', (), None),
          (3, 'VIA_D1_open_g4d2', f'--net VIA_D1 {S1} --gnd-ring 4 2', (), None), (3, 'VIA_D1_open_g4d1', f'--net VIA_D1 {S1} --gnd-ring 4 1 {FLD}', ZS, None),
          (3, 'VIA_D1_open_g4d1_st10', f'--net VIA_D1 {S1} --gnd-ring 4 1 --stitch 10', (), None)]
# 4章 グラウンドバウンス (L2-L3間の電圧を記録する)
GB = f'{E4} --bounce'
CASES += [(4, n + '_gb', f'--net {o} {GB}', ('bounce',), '') for n, o in (
    ('VIA_NONE', 'VIA_NONE'), ('VIA_D3', 'VIA_D3'), ('VIA_D1', 'VIA_D1'), ('VIA_D1_g4d1', 'VIA_D1 --gnd-ring 4 1'),
    ('VIA_NONE_core0.25', 'VIA_NONE --core 0.25'), ('VIA_D1_cap0.5n', 'VIA_D1 --decap 0.5 1'),
    ('VIA_NONE_v5', 'VIA_NONE --victim 5'), ('VIA_NONE_core0.25_v5', 'VIA_NONE --core 0.25 --victim 5'),
    ('VIA_D1_v5', 'VIA_D1 --victim 5'), ('VIA_D1_g4d1_v5', 'VIA_D1 --gnd-ring 4 1 --victim 5'),
    ('VIA_D1_open_nogv', 'VIA_D1 --open-edge 20 30 15 20 --no-gnd-via'), ('VIA_D1_open', 'VIA_D1 --open-edge 20 30 15 20'),
    ('VIA_D1_open_g4d1', 'VIA_D1 --open-edge 20 30 15 20 --gnd-ring 4 1'))]
CASES += [(5, 'LEN25_r1.5', '--net LEN25 --refine 1.5', (), 'check_LEN25_r1.5'), (5, 'VIA_D3_r1.4', f'--net VIA_D3 --refine 1.4 {E4}', (), 'check_VIA_D3_r1.4'),
          (5, 'm16/VIA_D1', f'--net VIA_D1 --margin 16 {E4} --out {RAW}/m16', (), 'check_margin16_VIA_D1'),
          (5, 'm16/VIA_NONE', f'--net VIA_NONE --margin 16 {E4} --out {RAW}/m16', (), 'check_margin16_VIA_NONE')]
O, N, G4 = 'VIA_D1_open', 'VIA_D1_open_nogv', 'VIA_D1_open_g4d1'
# (コマンド, 必要な追加データ)
FIGS = [('analyze.py', []), ('via_count.py', []), (f'fields.py {RAW}', [('LEN100', 'Et'), (O, 'Et'), (N, 'Et')]),
        (f'section.py {RAW}', [(c, p) for c in (O, N) for p in ('Exz', 'Eyz')]), (f'leak_direction.py {RAW}', [(O, 'Eyz'), (N, 'Eyz'), (N, 'Et')]),
        (f'bounce.py {RAW}', [(c[1], 'bounce') for c in CASES if c[0] == 4]),
        (f'movie.py {RAW}', [(c, p) for c in (N, O, G4) for p in ('Exz', 'Et')])]


FILE = {'bounce': 'bounce.csv'}


def done(name, fields):
    return all(os.path.exists(f'{RAW}/{name}/{x}') for x in ['sparam.s2p'] + [FILE.get(p, p + '.h5') for p in fields])


def run(cmd):
    return subprocess.run([sys.executable] + cmd.split()).returncode


def main():
    opt = sys.argv[1:]
    if [o for o in opt if o not in ('--list', '--figures')]:
        sys.exit(__doc__)
    if '--list' in opt:
        for ch, n, o, h, _ in CASES:
            print(f'[{ch}章{" 計算済み" if done(n, h) else ""}] python kicad2openems.py {BOARD} {o}')
        [print(f'[図・表] python {c}') for c, _ in FIGS]
        return
    if '--figures' not in opt:
        for i, (ch, n, o, h, _) in enumerate(CASES, 1):
            head = f'=== {i}/{len(CASES)} {n} ({ch}章)'
            if done(n, h):
                print(head, ': 計算済みのため飛ばします', flush=True); continue
            print(head, flush=True); t = time.time()
            if run(f'kicad2openems.py {BOARD} {o}') or not done(n, h):
                sys.exit(f'{n} の計算に失敗しました。もう一度 python run_all.py を実行すると、ここから再開します。')
            print(f'=== {n} 完了: {(time.time() - t) / 60:.1f}分', flush=True)
    os.makedirs(SP, exist_ok=True)
    for _, n, _, _, s in CASES:
        if s != '' and os.path.exists(f'{RAW}/{n}/sparam.s2p'):
            shutil.copy(f'{RAW}/{n}/sparam.s2p', f'{SP}/{s or n}.s2p')
    bad = []
    for c, need in FIGS:
        miss = [x for x in (f'{RAW}/{n}/{FILE.get(p, p + ".h5")}' for n, p in need) if not os.path.exists(x)]
        if miss:
            print(f'=== {c}: 必要なデータがないため飛ばします ({miss[0]} など)', flush=True); bad.append(c); continue
        if c.startswith('movie') and not shutil.which('ffmpeg'):
            print(f'=== {c}: ffmpeg が見つからないため飛ばします', flush=True); bad.append(c); continue
        print(f'=== {c}', flush=True)
        if run(c):
            bad.append(c)
    print('\n作れなかったもの: ' + ', '.join(bad) if bad else '\nすべて完了しました。')
    sys.exit(bool(bad))


if __name__ == '__main__':
    main()
