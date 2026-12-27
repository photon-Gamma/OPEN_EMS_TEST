# -*- coding: utf-8 -*-
"""openEMS検証用テスト基板 (KiCad) を生成する。

KiCad 7以降に付属する Python (pcbnew) で実行する:
  python make_test_board.py [出力.kicad_pcb]

4層 1.6mm: L1(信号) / L2(GND) / L3(GND) / L4(信号)
"""
import os
import re
import sys
import pcbnew
from pcbnew import FromMM, VECTOR2I

W50 = 0.38              # 50Ω狙いの線幅 [mm] (h=0.2mm, er=4.3)
VIA_D, VIA_DRILL = 0.6, 0.3
CLEARANCE = 0.2         # ベタとビアの間隔 → アンチパッド径 1.0mm
BOARD = (120.0, 100.0)

# (ネット名, x始点, y, 長さ, 線幅)
LINES = [
    ('LEN100', 10, 8, 100, W50),
    ('LEN50', 5, 17, 50, W50), ('W015', 65, 17, 50, 0.15),
    ('W025', 5, 26, 50, 0.25), ('W060', 65, 26, 50, 0.60),
    ('W100', 5, 35, 50, 1.00), ('LEN25', 65, 35, 25, W50),
]
# (ネット名, ビア中心x, y, リターンビアまでの距離[mm] / None=なし)
VIAS = [
    ('VIA_D1', 22, 55, 1.0), ('VIA_D2', 60, 55, 2.0), ('VIA_D3', 98, 55, 3.0),
    ('VIA_D5', 22, 81, 5.0), ('VIA_D10', 60, 81, 10.0), ('VIA_NONE', 98, 81, None),
]
VIA_ARM = 15.0          # ビアから各ポートまでの線長 [mm]

STACKUP = '''    (stackup
      (layer "F.SilkS" (type "Top Silk Screen"))
      (layer "F.Mask" (type "Top Solder Mask") (thickness 0))
      (layer "F.Cu" (type "copper") (thickness 0.018))
      (layer "dielectric 1" (type "prepreg") (thickness 0.2) (material "FR4") (epsilon_r 4.3) (loss_tangent 0.02))
      (layer "In1.Cu" (type "copper") (thickness 0.035))
      (layer "dielectric 2" (type "core") (thickness 1.094) (material "FR4") (epsilon_r 4.3) (loss_tangent 0.02))
      (layer "In2.Cu" (type "copper") (thickness 0.035))
      (layer "dielectric 3" (type "prepreg") (thickness 0.2) (material "FR4") (epsilon_r 4.3) (loss_tangent 0.02))
      (layer "B.Cu" (type "copper") (thickness 0.018))
      (layer "B.Mask" (type "Bottom Solder Mask") (thickness 0))
      (layer "B.SilkS" (type "Bottom Silk Screen"))
      (copper_finish "None")
      (dielectric_constraints yes)
    )
'''


def mm(x, y):
    return VECTOR2I(FromMM(float(x)), FromMM(float(y)))


def main(out):
    out = os.path.abspath(out)
    b = pcbnew.NewBoard(out)
    b.SetCopperLayerCount(4)
    ds = b.GetDesignSettings()
    ds.SetBoardThickness(FromMM(1.6))
    ds.m_TrackMinWidth = FromMM(0.15)
    ds.m_MinClearance = FromMM(0.15)

    def net(name):
        n = b.FindNet(name)
        if n is None:
            n = pcbnew.NETINFO_ITEM(b, name)
            b.Add(n)
        return n

    gnd = net('GND')

    def track(n, x0, y0, x1, y1, w, layer):
        t = pcbnew.PCB_TRACK(b)
        t.SetStart(mm(x0, y0)); t.SetEnd(mm(x1, y1))
        t.SetWidth(FromMM(w)); t.SetLayer(layer); t.SetNet(n)
        b.Add(t)

    def via(n, x, y):
        v = pcbnew.PCB_VIA(b)
        v.SetPosition(mm(x, y)); v.SetWidth(FromMM(VIA_D)); v.SetDrill(FromMM(VIA_DRILL))
        v.SetNet(n)
        b.Add(v)

    def port(n, ref, x, y, w, bottom=False):
        """測定ポートになる1パッドのフットプリント (openEMS側で50Ωポートに置換)"""
        f = pcbnew.FOOTPRINT(b)
        f.SetReference(ref); f.SetValue('PORT_50R')
        f.SetPosition(mm(x, y))
        f.SetAttributes(pcbnew.FP_EXCLUDE_FROM_BOM | pcbnew.FP_EXCLUDE_FROM_POS_FILES | pcbnew.FP_BOARD_ONLY)
        p = pcbnew.PAD(f)
        p.SetNumber('1'); p.SetAttribute(pcbnew.PAD_ATTRIB_SMD)
        p.SetShape(pcbnew.PAD_SHAPE_RECT)
        p.SetSize(mm(0.4, w)); p.SetPosition(mm(x, y))
        p.SetLayerSet(pcbnew.LSET(pcbnew.F_Cu)); p.SetNet(n)
        f.Add(p)
        f.Reference().SetPosition(mm(x, y - 1.6)); f.Value().SetVisible(False)
        b.Add(f)
        if bottom:
            f.Flip(mm(x, y), False)

    def text(s, x, y):
        t = pcbnew.PCB_TEXT(b)
        t.SetText(s); t.SetPosition(mm(x, y)); t.SetLayer(pcbnew.F_SilkS)
        t.SetTextSize(mm(1, 1)); t.SetTextThickness(FromMM(0.15))
        b.Add(t)

    j = 1
    for name, x, y, length, w in LINES:
        n = net(name)
        track(n, x, y, x + length, y, w, pcbnew.F_Cu)
        port(n, f'J{j}', x, y, w); port(n, f'J{j + 1}', x + length, y, w)
        text(f'{name}  L={length} W={w}', x + length / 2, y - 2.2)
        j += 2
    for name, x, y, d in VIAS:
        n = net(name)
        track(n, x - VIA_ARM, y, x, y, W50, pcbnew.F_Cu)
        track(n, x, y, x + VIA_ARM, y, W50, pcbnew.B_Cu)
        via(n, x, y)
        if d is not None:
            via(gnd, x, y + d)
        port(n, f'J{j}', x - VIA_ARM, y, W50)
        port(n, f'J{j + 1}', x + VIA_ARM, y, W50, bottom=True)
        text(f'{name}  GND via: {"none" if d is None else str(d) + "mm"}', x, y - 2.5)
        j += 2

    pts = [(0, 0), (BOARD[0], 0), BOARD, (0, BOARD[1])]
    for a, c in zip(pts, pts[1:] + pts[:1]):
        s = pcbnew.PCB_SHAPE(b)
        s.SetShape(pcbnew.SHAPE_T_SEGMENT); s.SetStart(mm(*a)); s.SetEnd(mm(*c))
        s.SetLayer(pcbnew.Edge_Cuts); s.SetWidth(FromMM(0.1))
        b.Add(s)
    for layer in (pcbnew.In1_Cu, pcbnew.In2_Cu):
        z = pcbnew.ZONE(b)
        z.SetLayer(layer); z.SetNet(gnd); z.SetLocalClearance(FromMM(CLEARANCE))
        z.SetMinThickness(FromMM(0.2)); z.SetPadConnection(pcbnew.ZONE_CONNECTION_FULL)
        o = z.Outline(); o.NewOutline()
        for x, y in [(0.5, 0.5), (BOARD[0] - .5, 0.5), (BOARD[0] - .5, BOARD[1] - .5), (0.5, BOARD[1] - .5)]:
            o.Append(FromMM(x), FromMM(y))
        b.Add(z)
    pcbnew.ZONE_FILLER(b).Fill(b.Zones())
    b.BuildConnectivity()
    pcbnew.SaveBoard(out, b)

    # 積層情報 (pcbnew API では設定できないためファイルへ直接書く)
    s = open(out, encoding='utf-8').read()
    if '(stackup' not in s:
        s = re.sub(r'\(setup\s*\n', lambda m: '(setup\n' + STACKUP, s, count=1)
        open(out, 'w', encoding='utf-8').write(s)
    b = pcbnew.LoadBoard(out)
    pcbnew.WriteDRCReport(b, os.path.splitext(out)[0] + '_drc.txt', pcbnew.EDA_UNITS_MILLIMETRES, True)
    print('saved', out)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'openems_test_board.kicad_pcb')
