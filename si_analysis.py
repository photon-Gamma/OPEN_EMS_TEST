# -*- coding: utf-8 -*-
"""kicad2openems.py が出力した .s2p を後処理する関数群"""
import numpy as np

C0 = 299792458.0; MU0 = 4e-7 * np.pi; ETA0 = 376.730


def load(path):
    a = np.loadtxt(path, comments=('!', '#'))
    return a[:, 0], a[:, 1] + 1j * a[:, 2], a[:, 3] + 1j * a[:, 4]


def s2abcd(s11, s21, z0=50.0):
    """対称2ポート (S22=S11) の S → ABCD"""
    A = ((1 + s11) * (1 - s11) + s21**2) / (2 * s21)
    B = z0 * ((1 + s11)**2 - s21**2) / (2 * s21)
    C = ((1 - s11)**2 - s21**2) / (2 * s21) / z0
    return np.moveaxis(np.array([[A, B], [C, A]]), 2, 0)


def abcd2s(m, z0=50.0, zl=None):
    zl = zl or z0
    A, B, C, D = m[:, 0, 0], m[:, 0, 1], m[:, 1, 0], m[:, 1, 1]
    den = A * zl + B + C * z0 * zl + D * z0
    return (A * zl + B - C * z0 * zl - D * z0) / den, 2 * np.sqrt(z0 * zl) / den


def gamma_from_two_lengths(m1, m2, dl):
    """長さの違う2本の線路の M2·M1^-1 の固有値から、ポートの影響を消して伝搬定数を求める"""
    ev = np.linalg.eigvals(m2 @ np.linalg.inv(m1))
    ev = np.where(abs(ev[:, 0]) >= abs(ev[:, 1]), ev[:, 0], ev[:, 1])
    ph = np.unwrap(np.angle(ev)); ph -= 2 * np.pi * np.round(ph[0] / 2 / np.pi)
    if ph[-1] < 0:
        ph = -ph
    return np.log(abs(ev)) / dl + 1j * ph / dl


def z0_line(m):
    """長さ方向に一様な線路の特性インピーダンス sqrt(B/C)"""
    z = np.sqrt(m[:, 0, 1] / m[:, 1, 0]); return np.where(z.real < 0, -z, z)


def line_abcd(g, zc, l):
    c, s = np.cosh(g * l), np.sinh(g * l)
    return np.moveaxis(np.array([[c, zc * s], [s / zc, c]]), 2, 0)


def hammerstad_jensen(w, h, er, t=0.0):
    u = w / h
    if t > 0:       # 銅厚による等価幅の増加
        T = t / h
        du1 = T / np.pi * np.log(1 + 4 * np.e / (T / np.tanh(np.sqrt(6.517 * u))**2))
        u = u + 0.5 * (1 + 1 / np.cosh(np.sqrt(er - 1))) * du1
    a = 1 + np.log((u**4 + (u / 52)**2) / (u**4 + .432)) / 49 + np.log(1 + (u / 18.1)**3) / 18.7
    b = 0.564 * ((er - .9) / (er + 3))**.053
    ee = (er + 1) / 2 + (er - 1) / 2 * (1 + 10 / u)**(-a * b)
    f = 6 + (2 * np.pi - 6) * np.exp(-(30.666 / u)**.7528)
    return ETA0 / (2 * np.pi) * np.log(f / u + np.sqrt(1 + (2 / u)**2)) / np.sqrt(ee), ee


def loss_theory(f, w, h, er, tand, sigma=56e6):
    """マイクロストリップの損失の近似式 [dB/m] (導体, 誘電体)。平滑な銅箔"""
    z, ee = hammerstad_jensen(w, h, er)
    rs = np.sqrt(np.pi * f * MU0 / sigma)
    ac = 8.686 * rs / (z * w * 1e-3) * np.exp(-1.2 * (z * np.sqrt(ee) / ETA0)**.7)     # Hammerstad-Jensen の電流分布係数
    ad = 8.686 * np.pi * f / C0 * er * (ee - 1) / (np.sqrt(ee) * (er - 1)) * tand
    return ac, ad


def step_response(f, H, tr, tmax, n=2**15, v=1.0):
    """伝達関数 H(f) に、立上り時間 tr (10-90%) のガウス形ステップを通した波形"""
    dt = tmax * 4 / n
    fk = np.fft.rfftfreq(n, dt)
    Hi = np.interp(fk, np.r_[0, f], np.r_[H[0].real, H.real], right=0) + 1j * np.interp(fk, np.r_[0, f], np.r_[0, H.imag], right=0)
    t = np.arange(n) * dt
    from scipy.special import erf
    s = tr / 2.563
    x = 0.5 * (1 + erf((t - tmax * .1) / s / np.sqrt(2))) - 0.5 * (1 + erf((t - tmax * 2.1) / s / np.sqrt(2)))
    y = np.fft.irfft(np.fft.rfft(x) * Hi, n)
    k = t < tmax
    return t[k] - tmax * .1, v * y[k], v * x[k]
