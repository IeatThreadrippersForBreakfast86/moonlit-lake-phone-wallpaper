#!/usr/bin/env python3
"""Render a seamless, portrait phone-wallpaper video from a still night-lake image.

The animation is built from the supplied image:
  * slow breathing camera move
  * existing clouds warped by travelling wind fields (the Moon stays rigid)
  * cool cloud wisps and moonlit mist drifting across the shore
  * rippling water with a shimmering Moon reflection
  * breathing Moon halo, twinkling stars and one faint meteor
  * fine film grain to prevent banding in dark gradients

Every motion uses whole cycles per loop, so the last frame flows into the first.
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass

import cv2
import imageio_ffmpeg
import numpy as np

TWO_PI = 2.0 * math.pi
SRC_W, SRC_H = 720, 1600
MARGIN = 1.08

# Scene landmarks measured in source-image pixels (x, y).
MOON_X, MOON_Y, MOON_R = 410.0, 592.0, 52.0
SHORE_Y = 1194.0

# Colour constants are BGR (OpenCV order), matched to the source image:
# cool blue-grey night around a warm cream Moon.
GLOW_COLOR = (0.76, 0.82, 0.90)
GLINT_COLOR = (0.62, 0.66, 0.72)
CLOUD_COLOR_1 = (0.72, 0.69, 0.67)
CLOUD_COLOR_2 = (0.60, 0.65, 0.72)
MIST_COLOR_1 = (0.68, 0.64, 0.61)
MIST_COLOR_2 = (0.61, 0.60, 0.59)
STAR_COLOR = (0.88, 0.90, 0.94)
METEOR_COLOR = (0.82, 0.89, 0.98)

# Very dark, blue-biased pixels can clip slightly during 4:2:0 conversion.
# This tiny lift (in 8-bit code values) restores the intended shadow levels
# after encoding; it is compensated before quantization, so blacks stay black.
ENCODE_LIFT_BGR = (2.8, 2.1, 2.8)

# Stars already visible in the photograph (x, y, additive peak strength).
EXISTING_STARS = [
    (654, 58, 0.200),
    (494, 242, 0.105),
    (627, 395, 0.105),
    (648, 152, 0.045),
    (559, 208, 0.036),
    (590, 190, 0.028),
    (633, 345, 0.036),
]

# A few very faint stars added in clear, dark parts of the upper sky.
# They twinkle gently and stay far dimmer than the photographed stars.
EXTRA_STARS = [
    (520, 30, 0.085), (596, 82, 0.055), (680, 112, 0.075), (608, 272, 0.050),
    (692, 305, 0.060), (458, 72, 0.055), (350, 26, 0.060), (236, 18, 0.070),
    (152, 70, 0.045), (684, 452, 0.060), (552, 326, 0.048), (470, 304, 0.045),
    (316, 118, 0.045), (102, 158, 0.040), (606, 472, 0.042), (704, 520, 0.048),
    (706, 14, 0.050), (436, 28, 0.040),
]


def smoothstep(edge0, edge1, x):
    """Cubic smoothstep that works for arrays and scalars."""
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def periodic_spectral_tile(width, height, rng, *, stretch_x, beta, q_lo, q_hi):
    """Periodic fBm-like noise tile built in the frequency domain.

    The tile repeats exactly in both axes. Horizontal stretching makes soft,
    wind-drawn cloud and fog shapes instead of round blobs.
    """
    fy = np.fft.fftfreq(height).astype(np.float32)[:, None]
    fx = np.fft.rfftfreq(width).astype(np.float32)[None, :]
    q = np.sqrt((fx * stretch_x) ** 2 + fy ** 2)
    amp = np.power(q + q_lo, -beta) * np.exp(-((q / q_hi) ** 2))
    amp[0, 0] = 0.0
    white = rng.standard_normal((height, width)).astype(np.float32)
    field = np.fft.irfft2(np.fft.rfft2(white) * amp, s=(height, width)).astype(np.float32)
    field -= field.mean()
    field /= field.std() + 1e-6
    return field


def wisp_tile(period, height, rng, K, *, coarse_stretch, fine_stretch, fine_weight,
              beta, q_lo, q_hi, fine_beta=0.85, fine_q_lo=0.008, fine_q_hi=0.090):
    """Two-scale periodic tile: broad wind-drawn wisps plus finer torn detail."""
    coarse = periodic_spectral_tile(
        period, height, rng, stretch_x=coarse_stretch, beta=beta,
        q_lo=q_lo / K, q_hi=q_hi / K,
    )
    fine = periodic_spectral_tile(
        period, height, rng, stretch_x=fine_stretch, beta=fine_beta,
        q_lo=fine_q_lo / K, q_hi=fine_q_hi / K,
    )
    out = coarse + np.float32(fine_weight) * fine
    out -= out.mean()
    out /= out.std() + 1e-6
    return out.astype(np.float32)


def scroll_sample(tile, width, shift):
    """Sample periodic tile columns over `width` pixels with a horizontal shift."""
    period = tile.shape[1]
    pos = (np.arange(width, dtype=np.float32) - np.float32(shift)) % np.float32(period)
    i0 = np.floor(pos).astype(np.int32)
    frac = (pos - i0).astype(np.float32)[None, :]
    i1 = (i0 + 1) % period
    return tile[:, i0] * (1.0 - frac) + tile[:, i1] * frac


@dataclass
class OverlayLayer:
    tile: np.ndarray
    mask: np.ndarray
    color: tuple
    depth: float
    lo: float
    hi: float
    cycles: int
    period: float  # in canvas pixels
    y0: int
    y1: int


class WallpaperRenderer:
    def __init__(self, source_path, width=1080, height=2400, fps=30, seconds=15.0, seed=18):
        self.W, self.H = int(width), int(height)
        self.fps = int(fps)
        self.seconds = float(seconds)
        self.frames = int(round(self.fps * self.seconds))
        self.rng = np.random.default_rng(seed)
        self.t0 = time.time()

        # A slightly oversized working canvas gives every effect room for its
        # displacement and leaves a safe margin for the slow camera move.
        self.CW = int(round(self.W * MARGIN))
        self.CH = int(round(self.H * MARGIN))
        self.SX = self.CW / SRC_W
        self.SY = self.CH / SRC_H
        self.K = self.CW / 1166.0  # full-HD canvas is 1166 px wide; drafts are smaller

        source = cv2.imread(source_path, cv2.IMREAD_COLOR)
        if source is None:
            raise FileNotFoundError(f"Could not read source image: {source_path}")
        source = cv2.resize(source, (SRC_W, SRC_H), interpolation=cv2.INTER_AREA)
        src = source.astype(np.float32) / 255.0

        base = cv2.resize(src, (self.CW, self.CH), interpolation=cv2.INTER_LANCZOS4)
        # Very light unsharp mask restores crispness after the upscale without
        # amplifying the source JPEG's compression noise.
        soft = cv2.GaussianBlur(base, (0, 0), sigmaX=1.25 * self.K, sigmaY=1.25 * self.K)
        base = np.clip(base + 0.12 * (base - soft), 0.0, 1.0).astype(np.float32)
        self.base = base

        self.MX = MOON_X * self.SX
        self.MY = MOON_Y * self.SY
        self.R = MOON_R * self.SX

        self.XX, self.YY = np.meshgrid(
            np.arange(self.CW, dtype=np.float32),
            np.arange(self.CH, dtype=np.float32),
        )
        self.XS = (self.XX / self.SX).astype(np.float32)
        self.YS = (self.YY / self.SY).astype(np.float32)

        self._prepare_sky()
        self._prepare_water()
        self._prepare_glow()
        self._prepare_stars()
        self._prepare_cloud_layers()
        self._prepare_mist_layers()
        self._prepare_meteor()
        self._prepare_grain()
        self._prepare_camera()

        print(
            f"[init] {self.W}x{self.H} @ {self.fps} fps, {self.seconds:g}s ({self.frames} frames), "
            f"canvas {self.CW}x{self.CH}, setup {time.time() - self.t0:.1f}s",
            flush=True,
        )

    # ------------------------------------------------------------------ setup
    def _prepare_sky(self):
        """Crop the sky region and precompute cloud-warp phases and masks."""
        self.sky_y1 = min(self.CH, int(math.ceil(1112.0 * self.SY)) + 3)
        sl = slice(0, self.sky_y1)
        xs = self.XS[sl]
        ys = self.YS[sl]
        xc = self.XX[sl]
        yc = self.YY[sl]

        r = np.sqrt((xc - self.MX) ** 2 + (yc - self.MY) ** 2) / self.R
        self.moon_rigid = (1.0 - smoothstep(0.94, 1.80, r)).astype(np.float32)
        tree_line = 1105.0 - 0.10 * xs
        self.sky_env = (1.0 - smoothstep(tree_line - 100.0, tree_line - 22.0, ys)).astype(np.float32)

        # Static phases; time is added as whole cycles per loop below.
        self.p_sx1 = (TWO_PI * xs / 390.0 + 0.9 * np.sin(TWO_PI * ys / 270.0)).astype(np.float32)
        self.p_sx2 = (TWO_PI * xs / 540.0 + TWO_PI * ys / 250.0 + 0.5).astype(np.float32)
        self.p_sy1 = (TWO_PI * xs / 430.0 + 1.5 * np.sin(TWO_PI * ys / 240.0) + 0.4).astype(np.float32)
        self.p_sy2 = (TWO_PI * xs / 640.0 - TWO_PI * ys / 330.0 + 1.0).astype(np.float32)

    def _prepare_water(self):
        self.water_y0 = max(0, int(math.floor(1190.0 * self.SY)))
        sl = slice(self.water_y0, self.CH)
        xs = self.XS[sl]
        ys = self.YS[sl]
        yw = ys - SHORE_Y
        pw = np.clip(yw / (SRC_H - SHORE_Y), 0.0, 1.0)
        wmask = smoothstep(0.0, 34.0, yw)
        self.AX = ((8.5 + 7.5 * pw) * self.K * wmask).astype(np.float32)
        self.AY = ((2.2 + 3.0 * pw) * self.K * wmask).astype(np.float32)

        # Ripple phases (in source-pixel units, amplitudes in canvas pixels).
        self.p_w1 = (
            TWO_PI * ys / 62.0
            + 1.15 * np.sin(TWO_PI * xs / 320.0)
            + 0.35 * np.sin(TWO_PI * xs / 125.0)
            + 0.3
        ).astype(np.float32)
        self.p_w2 = (
            TWO_PI * (ys / 31.0 + xs / 460.0)
            + 0.7 * np.sin(TWO_PI * xs / 220.0)
            + 0.9
        ).astype(np.float32)
        self.p_w3 = (
            TWO_PI * (ys / 105.0 - xs / 520.0)
            + 0.8 * np.sin(TWO_PI * ys / 180.0)
            + 0.4
        ).astype(np.float32)
        self.p_v1 = (
            TWO_PI * xs / 145.0
            + 1.4 * np.sin(TWO_PI * ys / 90.0)
            + 0.5
        ).astype(np.float32)
        self.p_v2 = (TWO_PI * (xs / 67.0 - ys / 130.0) + 1.2).astype(np.float32)

        # Shimmer phases for the reflection highlights.
        self.p_g1 = (TWO_PI * ys / 46.0 + 1.1 * np.sin(TWO_PI * xs / 210.0)).astype(np.float32)
        self.p_g2 = (TWO_PI * (ys / 23.0 + xs / 300.0)).astype(np.float32)

        # Isolate the bright ripples and the Moon's reflection from the still.
        gray = cv2.cvtColor(self.base, cv2.COLOR_BGR2GRAY)
        local = cv2.GaussianBlur(
            gray, (0, 0), sigmaX=36.0 * self.K, sigmaY=14.0 * self.K
        )
        glit = np.clip((gray - local - 0.010) / 0.170, 0.0, 1.0)
        glit *= smoothstep(1203.0, 1232.0, self.YS)
        self.glit = glit[sl].astype(np.float32)

    def _prepare_glow(self):
        rp = int(math.ceil(8.4 * self.R))
        self.glow_rp = rp
        ax = np.arange(-rp, rp + 1, dtype=np.float32)[None, :]
        ay = np.arange(-rp, rp + 1, dtype=np.float32)[:, None]
        r = np.sqrt(ax * ax + ay * ay) / self.R
        profile = (
            0.075 * np.exp(-0.5 * (r / 1.5) ** 2)
            + 0.035 * np.exp(-0.5 * (r / 4.0) ** 2)
            + 0.012 * np.exp(-0.5 * (r / 7.0) ** 2)
        )
        self.glow_profile = profile.astype(np.float32)

    def _prepare_stars(self):
        params = []
        for sx, sy, amp in EXISTING_STARS:
            params.append({
                "kind": "existing",
                "x": sx * self.SX,
                "y": sy * self.SY,
                "amp": amp,
                "sigma": 1.55 * self.K,
                "k": int(self.rng.integers(2, 6)),
                "phase": float(self.rng.random()),
            })
        for sx, sy, amp in EXTRA_STARS:
            params.append({
                "kind": "extra",
                "x": sx * self.SX,
                "y": sy * self.SY,
                "amp": amp,
                "sigma": 1.18 * self.K,
                "k": int(self.rng.integers(2, 7)),
                "phase": float(self.rng.random()),
            })
        self.stars = params

    def _prepare_cloud_layers(self):
        # Cloud-wisp layer: horizontally stretched, periodic noise tiles that
        # drift slowly across the Moon's cloud bank.
        self.c_y0 = int(330.0 * self.SY)
        self.c_y1 = int(770.0 * self.SY)
        h = self.c_y1 - self.c_y0
        xline = self.XS[0][None, :]
        yline = self.YS[self.c_y0:self.c_y1, 0][:, None]
        lit = np.clip(
            np.exp(-0.5 * (((xline - 410.0) / 195.0) ** 2 + ((yline - 603.0) / 80.0) ** 2))
            + 0.50 * np.exp(-0.5 * (((xline - 285.0) / 150.0) ** 2 + ((yline - 668.0) / 56.0) ** 2))
            + 0.35 * np.exp(-0.5 * (((xline - 545.0) / 150.0) ** 2 + ((yline - 656.0) / 52.0) ** 2)),
            0.0, 1.0,
        ).astype(np.float32)

        specs = [
            # period_full, cycles, depth, color, coarse_stretch, fine_stretch,
            # fine_weight, beta, q_lo, q_hi, lo, hi, seed
            (480.0, 1, 0.20, CLOUD_COLOR_1, 3.8, 2.2, 0.50, 1.10, 0.0025, 0.045, -0.20, 2.90, 211),
            (342.0, 1, 0.11, CLOUD_COLOR_2, 5.2, 2.8, 0.45, 1.05, 0.0030, 0.045, 0.20, 3.40, 212),
        ]
        self.cloud_layers = []
        for (period_full, cycles, depth, color, cx, fx, fw, beta, qlo, qhi,
             lo, hi, seed) in specs:
            period = max(64, int(round(period_full * self.K)))
            tile = wisp_tile(
                period, h, np.random.default_rng(seed), self.K,
                coarse_stretch=cx, fine_stretch=fx, fine_weight=fw,
                beta=beta, q_lo=qlo, q_hi=qhi,
            )
            self.cloud_layers.append(OverlayLayer(
                tile=tile, mask=lit, color=color, depth=depth,
                lo=lo, hi=hi, cycles=cycles, period=float(period),
                y0=self.c_y0, y1=self.c_y1,
            ))

    def _prepare_mist_layers(self):
        # Low mist drifting over the treeline and the top of the water.
        self.m_y0 = int(1130.0 * self.SY)
        self.m_y1 = int(min(SRC_H, 1247.0) * self.SY)
        h = self.m_y1 - self.m_y0
        xline = self.XS[0][None, :]
        yline = self.YS[self.m_y0:self.m_y1, 0][:, None]
        band = np.exp(-0.5 * ((yline - 1188.0) / 20.0) ** 2)
        env_x = np.clip(
            0.80 + 0.18 * np.sin(TWO_PI * xline / 520.0 + 0.7)
            + 0.10 * np.sin(TWO_PI * xline / 230.0 - 0.3),
            0.35, 1.10,
        )
        mask = (band * env_x).astype(np.float32)

        specs = [
            # period_full, cycles, depth, color, coarse_stretch, fine_stretch,
            # fine_weight, beta, q_lo, q_hi, lo, hi, seed
            (520.0, 1, 0.16, MIST_COLOR_1, 7.2, 3.8, 0.38, 1.15, 0.0035, 0.042, -0.10, 2.90, 301),
            (410.0, -1, 0.10, MIST_COLOR_2, 8.0, 4.2, 0.34, 1.15, 0.0035, 0.042, 0.20, 3.30, 302),
        ]
        self.mist_layers = []
        for (period_full, cycles, depth, color, cx, fx, fw, beta, qlo, qhi,
             lo, hi, seed) in specs:
            period = max(64, int(round(period_full * self.K)))
            tile = wisp_tile(
                period, h, np.random.default_rng(seed), self.K,
                coarse_stretch=cx, fine_stretch=fx, fine_weight=fw,
                beta=beta, q_lo=qlo, q_hi=qhi,
                fine_q_lo=0.007, fine_q_hi=0.075,
            )
            self.mist_layers.append(OverlayLayer(
                tile=tile, mask=mask, color=color, depth=depth,
                lo=lo, hi=hi, cycles=cycles, period=float(period),
                y0=self.m_y0, y1=self.m_y1,
            ))

    def _prepare_meteor(self):
        # One faint meteor crosses the clear upper-right sky around 61% of the loop.
        self.met_t0, self.met_t1 = 0.600, 0.655
        start = np.array([696.0 * self.SX, 84.0 * self.SY], dtype=np.float32)
        end = np.array([492.0 * self.SX, 240.0 * self.SY], dtype=np.float32)
        v = end - start
        length = float(np.hypot(v[0], v[1]))
        u = v / length
        n = np.array([-u[1], u[0]], dtype=np.float32)
        self.met_start = start
        self.met_length = length
        tail = 115.0 * self.K
        pad = 28.0 * self.K
        x0 = max(0, int(math.floor(min(start[0], end[0]) - pad)))
        x1 = min(self.CW, int(math.ceil(max(start[0], end[0]) + pad)))
        y0 = max(0, int(math.floor(min(start[1], end[1]) - pad - tail)))
        y1 = min(self.CH, int(math.ceil(max(start[1], end[1]) + pad)))
        self.met_roi = (y0, y1, x0, x1)
        qx = self.XX[y0:y1, x0:x1] - start[0]
        qy = self.YY[y0:y1, x0:x1] - start[1]
        self.met_s = (qx * u[0] + qy * u[1]).astype(np.float32)
        self.met_d = (qx * n[0] + qy * n[1]).astype(np.float32)
        self.met_perp_sigma = 2.3 * self.K
        self.met_decay = 34.0 * self.K
        self.met_head_sigma = 3.2 * self.K

    def _prepare_grain(self):
        # Static fine dither: it prevents banding in dark gradients without
        # causing grain "pulses" when the video encoder inserts keyframes.
        self.grain_field = self.rng.standard_normal((self.H, self.W), dtype=np.float32)
        self.grain_strength = 0.0028
        self.encode_lift = tuple(v / 255.0 for v in ENCODE_LIFT_BGR)

    def _prepare_camera(self):
        self.Kout = self.W / 1080.0

    # ------------------------------------------------------------- animation
    def _warp_base(self, t, dx_total_hint=False):
        """Warp sky clouds and water ripples; return frame and cloud field data."""
        # ---- sky (crop) ----
        dxr = self.K * (8.0 * math.sin(TWO_PI * t) + 2.5 * math.sin(TWO_PI * 2.0 * t + 0.8))
        dyr = self.K * (2.2 * math.sin(TWO_PI * t + 1.1) + 0.9 * math.sin(TWO_PI * 2.0 * t - 0.4))
        rel_x = self.K * (
            11.0 * np.sin(self.p_sx1 - TWO_PI * 1.0 * t)
            + 5.5 * np.sin(self.p_sx2 + TWO_PI * 2.0 * t)
        )
        rel_y = self.K * (
            4.0 * np.sin(self.p_sy1 - TWO_PI * 2.0 * t)
            + 2.4 * np.sin(self.p_sy2 + TWO_PI * 1.0 * t)
        )
        free = 1.0 - self.moon_rigid
        dx_sky = self.sky_env * (dxr + free * rel_x)
        dy_sky = self.sky_env * (dyr + free * rel_y)

        # ---- water (crop) ----
        w1 = np.sin(self.p_w1 - TWO_PI * 3.0 * t)
        w2 = np.sin(self.p_w2 - TWO_PI * 5.0 * t)
        w3 = np.sin(self.p_w3 - TWO_PI * 4.0 * t)
        v1 = np.sin(self.p_v1 - TWO_PI * 4.0 * t)
        v2 = np.sin(self.p_v2 - TWO_PI * 6.0 * t)
        dx_w = self.AX * (0.55 * w1 + 0.27 * w2 + 0.32 * w3)
        dy_w = self.AY * (0.65 * v1 + 0.35 * v2)

        mapx = self.XX.copy()
        mapy = self.YY.copy()
        mapx[:self.sky_y1] += dx_sky
        mapy[:self.sky_y1] += dy_sky
        mapx[self.water_y0:] += dx_w
        mapy[self.water_y0:] += dy_w

        frame = cv2.remap(
            self.base, mapx, mapy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101
        )
        return frame, dxr, dyr, dx_sky, dy_sky

    def _add_moon_glow(self, frame, t, dxr, dyr):
        rp = self.glow_rp
        cx = int(round(self.MX - dxr))
        cy = int(round(self.MY - dyr))
        x0, x1 = cx - rp, cx + rp + 1
        y0, y1 = cy - rp, cy + rp + 1
        if x0 < 0 or y0 < 0 or x1 > self.CW or y1 > self.CH:
            return
        pulse = 1.0 + 0.16 * math.sin(TWO_PI * 2.0 * t + 0.4) + 0.06 * math.sin(TWO_PI * 3.0 * t + 1.3)
        gp = self.glow_profile
        for c in range(3):
            a = gp * np.float32(pulse * GLOW_COLOR[c])
            roi = frame[y0:y1, x0:x1, c]
            roi[:] = 1.0 - (1.0 - roi) * (1.0 - a)
        return pulse

    def _add_water_shimmer(self, frame, t, pulse):
        sl = slice(self.water_y0, self.CH)
        shim = (
            0.42
            + 0.30 * np.sin(self.p_g1 - TWO_PI * 5.0 * t)
            + 0.20 * np.sin(self.p_g2 - TWO_PI * 7.0 * t)
        )
        np.clip(shim, 0.03, 1.0, out=shim)
        gain = np.float32((0.86 + 0.14 * pulse) * 0.62)
        energy = self.glit * shim * gain
        roi = frame[sl]
        for c in range(3):
            roi[..., c] += energy * np.float32(GLINT_COLOR[c])

    def _screen_layer(self, frame, layer: OverlayLayer, t):
        shift = layer.cycles * layer.period * t
        val = scroll_sample(layer.tile, self.CW, shift)
        alpha = smoothstep(layer.lo, layer.hi, val)
        alpha *= layer.mask
        alpha *= np.float32(layer.depth)
        roi = frame[layer.y0:layer.y1]
        for c in range(3):
            a = alpha * np.float32(layer.color[c])
            roi[..., c] = 1.0 - (1.0 - roi[..., c]) * (1.0 - a)

    def _add_star(self, frame, x, y, amp, sigma, halo=0.22):
        rad = int(math.ceil(3.1 * sigma * 3.0)) + 1
        x0 = max(0, int(math.floor(x)) - rad)
        x1 = min(self.CW, int(math.floor(x)) + rad + 1)
        y0 = max(0, int(math.floor(y)) - rad)
        y1 = min(self.CH, int(math.floor(y)) + rad + 1)
        if x0 >= x1 or y0 >= y1:
            return
        gx = (np.arange(x0, x1, dtype=np.float32)[None, :] - np.float32(x)) / np.float32(sigma)
        gy = (np.arange(y0, y1, dtype=np.float32)[:, None] - np.float32(y)) / np.float32(sigma)
        r2 = gx * gx + gy * gy
        profile = np.exp(-0.5 * r2) + np.float32(halo) * np.exp(-0.5 * r2 / 9.0)
        energy = profile * np.float32(amp)
        roi = frame[y0:y1, x0:x1]
        for c in range(3):
            roi[..., c] += energy * np.float32(STAR_COLOR[c])

    def _add_stars(self, frame, t, dx_sky, dy_sky):
        for star in self.stars:
            qx, qy = star["x"], star["y"]
            ix = min(self.CW - 1, max(0, int(round(qx))))
            iy = min(self.sky_y1 - 1, max(0, int(round(qy))))
            x = qx - float(dx_sky[iy, ix])
            y = qy - float(dy_sky[iy, ix])
            twinkle = 0.72 + 0.28 * math.cos(TWO_PI * (star["k"] * t + star["phase"]))
            self._add_star(frame, x, y, star["amp"] * twinkle, star["sigma"])

    def _add_meteor(self, frame, t):
        if t <= self.met_t0 or t >= self.met_t1:
            return
        p = (t - self.met_t0) / (self.met_t1 - self.met_t0)
        fade = float(smoothstep(0.0, 0.18, p) * (1.0 - smoothstep(0.60, 1.0, p)))
        if fade <= 0.0:
            return
        s_head = p * self.met_length
        ds = s_head - self.met_s
        d2 = (self.met_d / np.float32(self.met_perp_sigma)) ** 2
        tail = np.exp(-np.clip(ds, 0.0, None) / np.float32(self.met_decay)) * (ds >= -1.5)
        tail *= np.exp(-0.5 * d2) * 0.62
        head = np.exp(-0.5 * ((ds / np.float32(self.met_head_sigma)) ** 2 + d2 * 1.8)) * 1.05
        energy = (tail + head) * np.float32(fade * 0.72)
        y0, y1, x0, x1 = self.met_roi
        roi = frame[y0:y1, x0:x1]
        for c in range(3):
            roi[..., c] += energy * np.float32(METEOR_COLOR[c])

    def _camera_warp(self, frame, t):
        zoom = 1.038 - 0.016 * math.cos(TWO_PI * t)
        panx = self.Kout * (4.2 * math.sin(TWO_PI * t + 0.5) + 1.2 * math.sin(TWO_PI * 2.0 * t))
        pany = self.Kout * (2.4 * math.sin(TWO_PI * 2.0 * t + 0.7) + 0.8 * math.sin(TWO_PI * t))
        inv_z = 1.0 / zoom
        m = np.array([
            [inv_z, 0.0, self.CW * 0.5 + (panx - self.W * 0.5) * inv_z],
            [0.0, inv_z, self.CH * 0.5 + (pany - self.H * 0.5) * inv_z],
        ], dtype=np.float32)
        out = cv2.warpAffine(
            frame, m, (self.W, self.H), flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        out += (self.grain_field * np.float32(self.grain_strength))[..., None]
        for c in range(3):
            out[..., c] += np.float32(self.encode_lift[c])
        np.clip(out, 0.0, 1.0, out=out)
        return np.ascontiguousarray((out * 255.0 + 0.5).astype(np.uint8))

    # ----------------------------------------------------------------- render
    def render_time(self, t):
        """Render one frame at normalized loop time t in [0, 1)."""
        t = float(t) % 1.0
        frame, dxr, dyr, dx_sky, dy_sky = self._warp_base(t)

        pulse = self._add_moon_glow(frame, t, dxr, dyr) or 1.0
        self._add_water_shimmer(frame, t, pulse)

        for layer in self.cloud_layers:
            self._screen_layer(frame, layer, t)
        for layer in self.mist_layers:
            self._screen_layer(frame, layer, t)

        self._add_stars(frame, t, dx_sky, dy_sky)
        self._add_meteor(frame, t)
        return self._camera_warp(frame, t)

    def render_video(self, out_path, *, preset="slow", crf=16):
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        work_dir = os.path.join(here, "work")
        os.makedirs(work_dir, exist_ok=True)
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        log_path = os.path.join(work_dir, "ffmpeg_encode.log")
        vf = (
            "scale=in_range=pc:out_range=tv:out_color_matrix=bt709,"
            "format=yuv420p,"
            "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
        )
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "warning",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{self.W}x{self.H}", "-r", str(self.fps), "-i", "-",
            "-an", "-vf", vf,
            "-c:v", "libx264", "-preset", preset, "-crf", str(int(crf)),
            "-profile:v", "high", "-level", "4.2", "-pix_fmt", "yuv420p",
            "-g", str(self.fps * 2), "-keyint_min", str(self.fps),
            "-bf", "2", "-sc_threshold", "0",
            "-color_primaries", "bt709", "-color_trc", "bt709",
            "-colorspace", "bt709", "-color_range", "tv",
            "-movflags", "+faststart",
            "-metadata", "title=Moonlit Lake - Phone Wallpaper",
            out_path,
        ]
        print(f"[ffmpeg] {' '.join(cmd)}", flush=True)
        with open(log_path, "wb") as log:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)
            start = time.time()
            try:
                for i in range(self.frames):
                    t = i / self.frames
                    frame = self.render_time(t)
                    proc.stdin.write(frame.tobytes())
                    if i == 0 or (i + 1) % 30 == 0 or i == self.frames - 1:
                        elapsed = time.time() - start
                        rate = (i + 1) / max(elapsed, 1e-6)
                        eta = (self.frames - i - 1) / max(rate, 1e-6)
                        print(
                            f"[render] {i + 1}/{self.frames} frames "
                            f"({elapsed:.0f}s elapsed, {rate:.1f} fps, ETA {eta:.0f}s)",
                            flush=True,
                        )
            finally:
                try:
                    proc.stdin.close()
                except BrokenPipeError:
                    pass
                rc = proc.wait()
        if rc != 0:
            with open(log_path, "r", errors="replace") as f:
                tail = f.read()[-3000:]
            raise RuntimeError(f"ffmpeg failed with exit code {rc}:\n{tail}")
        size_mb = os.path.getsize(out_path) / (1024.0 * 1024.0)
        print(
            f"[done] {out_path} ({size_mb:.1f} MiB) in {time.time() - start:.0f}s; log: {log_path}",
            flush=True,
        )

    def save_cover(self, video_path, cover_path, quality=94):
        """Save the first decoded frame of the finished video as its cover image."""
        os.makedirs(os.path.dirname(os.path.abspath(cover_path)), exist_ok=True)
        cap = cv2.VideoCapture(video_path)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            raise RuntimeError(f"Could not read the first frame of {video_path}")
        cv2.imwrite(cover_path, frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        print(f"[cover] {cover_path} ({frame.shape[1]}x{frame.shape[0]})", flush=True)

    def save_stills(self, times, out_dir, quality=94):
        os.makedirs(out_dir, exist_ok=True)
        paths = []
        for t in times:
            frame = self.render_time(float(t) % 1.0)
            path = os.path.join(out_dir, f"still_{float(t) % 1.0:.3f}.jpg")
            cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
            paths.append(path)
            print(f"[still] {path}", flush=True)
        return paths


def parse_args():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default=os.path.join(here, "assets", "source.jpg"))
    p.add_argument("--out", default=os.path.join(here, "output", "moonlit-lake-wallpaper-1080x2400.mp4"))
    p.add_argument("--cover", default=os.path.join(here, "output", "cover.jpg"),
                   help="JPEG cover path (first video frame); use an empty string to skip")
    p.add_argument("--width", type=int, default=1080)
    p.add_argument("--height", type=int, default=2400)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--seconds", type=float, default=15.0)
    p.add_argument("--preset", default="slow")
    p.add_argument("--crf", type=int, default=16)
    p.add_argument("--seed", type=int, default=18)
    p.add_argument("--stills", default="", help="comma-separated normalized times, e.g. 0,0.25,0.61")
    p.add_argument("--stills-dir", default=os.path.join(here, "work", "preview"))
    return p.parse_args()


def main():
    args = parse_args()
    renderer = WallpaperRenderer(
        args.source, width=args.width, height=args.height,
        fps=args.fps, seconds=args.seconds, seed=args.seed,
    )
    if args.stills:
        times = [float(v.strip()) for v in args.stills.split(",") if v.strip()]
        renderer.save_stills(times, args.stills_dir)
        return
    renderer.render_video(args.out, preset=args.preset, crf=args.crf)
    if args.cover:
        renderer.save_cover(args.out, args.cover)


if __name__ == "__main__":
    main()
