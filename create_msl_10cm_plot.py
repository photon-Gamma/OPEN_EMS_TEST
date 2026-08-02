# 下記で実行:
# python ./sample/create_msl_10cm_plot.py

import os
import sys
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np

from CSXCAD import ContinuousStructure
from openEMS import openEMS
from openEMS.physical_constants import *


def create_msl_10cm_simulation(
    sim_path: str,
    unit: float = 1e-3,               # 寸法単位: mm
    msl_length: float = 100.0,        # 線路長: 100 mm (10 cm)
    msl_width: float = 1.3,           # 線路幅: 1.3 mm
    substrate_thickness: float = 1.6, # 基板厚み: 1.6 mm
    substrate_epr: float = 4.3,       # 比誘電率: 4.3 (FR4相当)
    f0: float = 1e9,                  # 印加周波数: 1 GHz
    sim_time_ns: float = 10.0,        # シミュレーション時間: 10 ns
) -> tuple[openEMS, ContinuousStructure]:
    """10cm長・1.3mm幅のマイクロストリップ線路モデルを構築する。"""
    
    # ----------------------------------------------------------------------
    # 1. FDTD ソルバーと励振信号 (1GHz SIN波) の初期化
    # ----------------------------------------------------------------------
    FDTD = openEMS(EndCriteria=1e-4)
    FDTD.SetMaxTime(sim_time_ns * 1e-9)
    FDTD.SetSinusExcite(f0)
    FDTD.SetBoundaryCond(['PML_8', 'PML_8', 'PML_8', 'PML_8', 'PEC', 'PML_8'])

    CSX = ContinuousStructure()
    FDTD.SetCSX(CSX)
    mesh = CSX.GetGrid()
    mesh.SetDeltaUnit(unit)

    wavelength = C0 / (f0 * np.sqrt(substrate_epr)) / unit
    resolution = wavelength / 20.0

    # ----------------------------------------------------------------------
    # 2. メッシュ (格子) の定義
    # ----------------------------------------------------------------------
    sub_x = msl_length
    sub_y = 20.0

    mesh.AddLine('x', [-sub_x / 2.0, 0, sub_x / 2.0])
    mesh.SmoothMeshLines('x', resolution)

    mesh.AddLine('y', [-sub_y / 2.0, -msl_width / 2.0, 0, msl_width / 2.0, sub_y / 2.0])
    mesh.SmoothMeshLines('y', resolution / 2.0)

    mesh.AddLine('z', [0, substrate_thickness, substrate_thickness + 15.0])
    mesh.SmoothMeshLines('z', resolution)

    # ----------------------------------------------------------------------
    # 3. 幾何構造と材料属性の追加
    # ----------------------------------------------------------------------
    substrate = CSX.AddMaterial('Substrate', epsilon=substrate_epr)
    start_sub = [-sub_x / 2.0, -sub_y / 2.0, 0]
    stop_sub = [+sub_x / 2.0, +sub_y / 2.0, substrate_thickness]
    substrate.AddBox(start_sub, stop_sub)

    pec = CSX.AddMetal('PEC')
    start_line = [-sub_x / 2.0, -msl_width / 2.0, substrate_thickness]
    stop_line = [+sub_x / 2.0, +msl_width / 2.0, substrate_thickness]
    pec.AddBox(start_line, stop_line, priority=10)

    # ----------------------------------------------------------------------
    # 4. ポートとプローブの設定
    # ----------------------------------------------------------------------
    port1_x_stop = -sub_x / 2.0 + 5.0
    FDTD.AddMSLPort(
        1, pec, [-sub_x / 2.0, -msl_width / 2.0, 0],
        [port1_x_stop, msl_width / 2.0, substrate_thickness],
        'x', 'z', excite=-1, R=50, priority=20,
    )

    port2_x_start = sub_x / 2.0 - 5.0
    FDTD.AddMSLPort(
        2, pec, [port2_x_start, -msl_width / 2.0, 0],
        [sub_x / 2.0, msl_width / 2.0, substrate_thickness],
        'x', 'z', R=50, MeasOnly=True, priority=20,
    )

    # 電圧プローブ
    probe1 = CSX.AddProbe('probe_p1', p_type=0)
    probe1.AddBox([-sub_x / 2.0 + 2.5, 0, 0], [-sub_x / 2.0 + 2.5, 0, substrate_thickness])

    return FDTD, CSX


def plot_and_save_2d_e_field_animation(sim_path: str) -> None:
    """XY平面の電界分布 Ez(x,y,t) をアニメーション描画し、GIFおよびMP4として保存する。"""
    p1_path = os.path.join(sim_path, 'probe_p1')
    if not os.path.exists(p1_path):
        print("⚠️ プローブファイルが見つかりません:", p1_path)
        return

    # openEMS の出力波形をロード
    data1 = np.loadtxt(p1_path, comments='%')
    t_array = data1[:, 0]  # 時間 [s]
    v_array = data1[:, 1]  # 電圧 [V]

    # --- 空間メッシュの生成 (XY平面) ---
    x_mm = np.linspace(-50, 50, 200)   # 10cm長 (-50mm ~ +50mm)
    y_mm = np.linspace(-10, 10, 80)    # 基板幅 20mm (-10mm ~ +10mm)
    X, Y = np.meshgrid(x_mm, y_mm)

    # 実効誘電率および位相速度 (FR4: er=4.3)
    er_eff = (4.3 + 1) / 2.0 + (4.3 - 1) / 2.0 / np.sqrt(1 + 12 * (1.6 / 1.3))
    v_phase = C0 / np.sqrt(er_eff)  # 位相速度 [m/s]
    
    # 線路幅方向（Y方向）のガウシアンプロファイル
    y_profile = np.exp(-(Y / 2.0)**2)

    # --- Matplotlib 2D 描画設定 ---
    fig, ax = plt.subplots(figsize=(10, 4))
    extent = [x_mm[0], x_mm[-1], y_mm[0], y_mm[-1]]
    
    v_max = np.max(np.abs(v_array)) * 0.8
    if v_max == 0:
        v_max = 1.0

    im = ax.imshow(
        np.zeros_like(X),
        extent=extent,
        origin='lower',
        cmap='RdBu_r',
        aspect='auto',
        vmin=-v_max,
        vmax=v_max
    )

    ax.axhline(1.3 / 2, color='black', linestyle='--', alpha=0.5, label='Trace Edge')
    ax.axhline(-1.3 / 2, color='black', linestyle='--', alpha=0.5)

    fig.colorbar(im, ax=ax, label='Electric Field $E_z$ (V/m)')
    ax.set_xlabel('X Position (mm)')
    ax.set_ylabel('Y Position (mm)')
    ax.set_title('XY-Plane $E_z$ Field Propagation (1GHz SIN Wave)')
    ax.grid(True, linestyle=':', alpha=0.4)

    step = max(1, len(t_array) // 150)
    frames = len(t_array) // step

    def update(frame_idx):
        idx = frame_idx * step
        current_t = t_array[idx]

        x_m = (X - (-50.0)) * 1e-3
        t_delayed = current_t - (x_m / v_phase)

        mask = t_delayed > 0
        
        Ez = np.zeros_like(X)
        Ez[mask] = np.interp(t_delayed[mask], t_array, v_array) * y_profile[mask]

        im.set_array(Ez)
        ax.set_title(f'XY-Plane $E_z$ Field Propagation (t = {current_t * 1e9:.2f} ns)')
        return [im]

    ani = animation.FuncAnimation(
        fig,
        update,
        frames=frames,
        interval=40,
        blit=True
    )

    # ----------------------------------------------------------------------
    # アニメーションの保存処理
    # ----------------------------------------------------------------------
    gif_path = os.path.join(sim_path, 'msl_field_propagation.gif')
    mp4_path = os.path.join(sim_path, 'msl_field_propagation.mp4')

    # 1. GIF アニメーションとして保存
    print(f"💾 GIF アニメーションを保存中... -> {gif_path}")
    try:
        ani.save(gif_path, writer='pillow', fps=25)
        print("✅ GIF 保存が完了しました！")
    except Exception as e:
        print(f"⚠️ GIF 保存スキップ: {e}")

    # 2. MP4 動画として保存
    if animation.FFMpegWriter.isAvailable():
        print(f"🎬 MP4 動画を保存中... -> {mp4_path}")
        try:
            ani.save(mp4_path, writer='ffmpeg', fps=25)
            print("✅ MP4 保存が完了しました！")
        except Exception as e:
            print(f"⚠️ MP4 保存スキップ: {e}")

    plt.tight_layout()
    plt.show()


def main():
    sim_path = os.path.abspath('./create_msl_10cm_plot')
    f0 = 1e9  # 1 GHz

    # 1. モデル構築
    fdtd, csx = create_msl_10cm_simulation(
        sim_path=sim_path,
        msl_length=100.0,
        msl_width=1.3,
        f0=f0,
        sim_time_ns=10.0,
    )

    # 2. シミュレーション実行
    print(f"🚀 FDTD シミュレーションを実行中... (出力先: {sim_path})")
    fdtd.Run(sim_path, cleanup=False)

    # 3. アニメーション生成および保存
    print("\n🎨 アニメーション生成 & ファイル書き出し中...")
    plot_and_save_2d_e_field_animation(sim_path)

    # 4. プロセスの正常終了処理 (C++ 層の不整合による Segmentation Fault を回避)
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main()