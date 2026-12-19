"""
Modern Dark UI Renderer & Dynamic Geometric Facial Mesh Overlay.

Features:
- Low-poly geometric face mesh (24 key facial landmarks + triangulated edges)
  that tracks the face dynamically and smoothly transitions color per emotion.
- Floating glowing emotion badge above the forehead.
- Modern dark dashboard layout with rounded cards for webcam & cat meme.
- Bottom emotion dock with 7 circular progress ring icons where the arc
  completion (0%..100%) visualizes the CNN's confidence for each emotion.
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config

# Inside Out "Headquarters" Midnight Indigo Palette (RGB)
BG_DARK = (11, 13, 30)
CARD_BG = (19, 22, 46)
CARD_BORDER = (46, 52, 92)
TRACK_RING = (38, 44, 80)
TEXT_PRIMARY = (244, 246, 255)
TEXT_MUTED = (156, 163, 204)

# Iconic Inside Out Memory Orb header colors (Joy, Sadness, Anger, Fear, Disgust)
HEADQUARTERS_ORBS = [
    (255, 217, 61),
    (74, 144, 255),
    (255, 68, 68),
    (178, 102, 255),
    (82, 224, 108),
]


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"]
        if bold
        else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def rgb_to_bgr(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    return (int(rgb[2]), int(rgb[1]), int(rgb[0]))


def lerp_color(
    c1: tuple[float, float, float],
    c2: tuple[float, float, float],
    alpha: float,
) -> tuple[float, float, float]:
    return (
        c1[0] + (c2[0] - c1[0]) * alpha,
        c1[1] + (c2[1] - c1[1]) * alpha,
        c1[2] + (c2[2] - c1[2]) * alpha,
    )


def draw_dynamic_face_box(
    bgr_frame: np.ndarray,
    face_box: tuple[int, int, int, int] | None,
    color_rgb: tuple[int, int, int],
    emotion_label: str,
    confidence: float,
    is_primary: bool = True,
) -> np.ndarray:
    """
    Draw a sleek modern glowing bounding box with accented corners + floating emotion pill
    around a detected face, dynamically colored by that face's emotion.
    """
    if face_box is None:
        return bgr_frame

    h, w = bgr_frame.shape[:2]
    x, y, fw, fh = face_box
    x1, y1 = max(2, x), max(2, y)
    x2, y2 = min(w - 2, x + fw), min(h - 2, y + fh)
    if x2 <= x1 or y2 <= y1:
        return bgr_frame

    color_bgr = rgb_to_bgr(color_rgb)

    # Subtle outer glow around the box
    glow = np.zeros_like(bgr_frame)
    cv2.rectangle(glow, (x1, y1), (x2, y2), color_bgr, 4 if is_primary else 2, cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (11, 11), 0)
    out = cv2.addWeighted(bgr_frame, 1.0, glow, 0.45 if is_primary else 0.25, 0)

    # Crisp thin full rectangle border
    cv2.rectangle(out, (x1, y1), (x2, y2), color_bgr, 2 if is_primary else 1, cv2.LINE_AA)

    # Bold corner accent brackets for a modern HUD look
    corner_len = max(12, min(26, int(min(fw, fh) * 0.18)))
    thick = 3 if is_primary else 2
    # Top-left
    cv2.line(out, (x1, y1), (x1 + corner_len, y1), (255, 255, 255), thick, cv2.LINE_AA)
    cv2.line(out, (x1, y1), (x1, y1 + corner_len), (255, 255, 255), thick, cv2.LINE_AA)
    # Top-right
    cv2.line(out, (x2, y1), (x2 - corner_len, y1), (255, 255, 255), thick, cv2.LINE_AA)
    cv2.line(out, (x2, y1), (x2, y1 + corner_len), (255, 255, 255), thick, cv2.LINE_AA)
    # Bottom-left
    cv2.line(out, (x1, y2), (x1 + corner_len, y2), (255, 255, 255), thick, cv2.LINE_AA)
    cv2.line(out, (x1, y2), (x1, y2 - corner_len), (255, 255, 255), thick, cv2.LINE_AA)
    # Bottom-right
    cv2.line(out, (x2, y2), (x2 - corner_len, y2), (255, 255, 255), thick, cv2.LINE_AA)
    cv2.line(out, (x2, y2), (x2, y2 - corner_len), (255, 255, 255), thick, cv2.LINE_AA)

    # Floating emotion pill badge above the box (Inside Out character name)
    display_name = config.EMOTION_DISPLAY_NAMES.get(emotion_label, emotion_label)
    badge_text = f"{display_name.upper()}  {int(round(confidence * 100))}%"
    pil_img = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)).convert("RGBA")
    overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _load_font(14, bold=True)

    bbox = draw.textbbox((0, 0), badge_text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 12, 6
    pill_w = tw + pad_x * 2 + 12
    pill_h = th + pad_y * 2

    px = max(8, min(w - pill_w - 8, (x1 + x2) // 2 - pill_w // 2))
    py = max(8, y1 - pill_h - 10)

    draw.rounded_rectangle(
        [px, py, px + pill_w, py + pill_h],
        radius=pill_h // 2,
        fill=(13, 18, 30, 215),
        outline=(*color_rgb, 240 if is_primary else 180),
        width=2 if is_primary else 1,
    )
    dot_r = 4
    dot_cx = px + 12
    dot_cy = py + pill_h // 2
    draw.ellipse(
        [dot_cx - dot_r, dot_cy - dot_r, dot_cx + dot_r, dot_cy + dot_r],
        fill=(*color_rgb, 255),
    )
    draw.text(
        (px + 22, py + pad_y - 1),
        badge_text,
        font=font,
        fill=(248, 250, 252, 255),
    )

    combined = Image.alpha_composite(pil_img, overlay).convert("RGB")
    return cv2.cvtColor(np.array(combined), cv2.COLOR_RGB2BGR)


def _draw_emotion_icon(
    draw: ImageDraw.ImageDraw,
    emotion: str,
    cx: int,
    cy: int,
    r: int,
    color: tuple[int, int, int],
) -> None:
    """Draw a crisp minimalist vector emotion icon centered at (cx, cy)."""
    lw = max(2, r // 7)
    eye_dx = int(r * 0.34)
    eye_y = cy - int(r * 0.16)
    eye_r = max(2, int(r * 0.11))

    if emotion == "happy":
        # Smiling curved eyes (^ ^) + joyful smile arc
        for sign in (-1, 1):
            ex = cx + sign * eye_dx
            draw.arc(
                [ex - eye_r * 2, eye_y - eye_r, ex + eye_r * 2, eye_y + eye_r * 2],
                start=200,
                end=340,
                fill=color,
                width=lw,
            )
        mw = int(r * 0.52)
        draw.arc(
            [cx - mw, cy - int(r * 0.15), cx + mw, cy + int(r * 0.55)],
            start=15,
            end=165,
            fill=color,
            width=lw + 1,
        )

    elif emotion == "sad":
        # Drooping brows, eyes, frown + cute teardrop
        for sign in (-1, 1):
            ex = cx + sign * eye_dx
            draw.ellipse([ex - eye_r, eye_y - eye_r, ex + eye_r, eye_y + eye_r], fill=color)
        # Drooping eyebrows
        draw.line([cx - eye_dx - 5, eye_y - 7, cx - eye_dx + 5, eye_y - 11], fill=color, width=lw)
        draw.line([cx + eye_dx - 5, eye_y - 11, cx + eye_dx + 5, eye_y - 7], fill=color, width=lw)
        # Sad frown
        mw = int(r * 0.42)
        draw.arc(
            [cx - mw, cy + int(r * 0.18), cx + mw, cy + int(r * 0.68)],
            start=205,
            end=335,
            fill=color,
            width=lw,
        )
        # Little teardrop under right eye
        tx, ty = cx + eye_dx + 4, eye_y + 9
        draw.ellipse([tx - 2, ty - 2, tx + 2, ty + 3], fill=(96, 185, 255))

    elif emotion == "angry":
        # Sharp V-shaped brows + fierce eyes + stern frown
        for sign in (-1, 1):
            ex = cx + sign * eye_dx
            draw.ellipse([ex - eye_r, eye_y - eye_r + 2, ex + eye_r, eye_y + eye_r + 2], fill=color)
        draw.line([cx - eye_dx - 6, eye_y - 10, cx - 2, eye_y - 4], fill=color, width=lw + 1)
        draw.line([cx + eye_dx + 6, eye_y - 10, cx + 2, eye_y - 4], fill=color, width=lw + 1)
        mw = int(r * 0.42)
        draw.arc(
            [cx - mw, cy + int(r * 0.18), cx + mw, cy + int(r * 0.66)],
            start=200,
            end=340,
            fill=color,
            width=lw + 1,
        )

    elif emotion == "surprise":
        # High arched brows + wide eyes + O-mouth
        for sign in (-1, 1):
            ex = cx + sign * eye_dx
            draw.ellipse(
                [ex - eye_r - 1, eye_y - eye_r - 1, ex + eye_r + 1, eye_y + eye_r + 1],
                outline=color,
                width=lw,
            )
            draw.arc(
                [ex - 6, eye_y - 14, ex + 6, eye_y - 4],
                start=200,
                end=340,
                fill=color,
                width=lw,
            )
        mr_x, mr_y = int(r * 0.22), int(r * 0.28)
        draw.ellipse(
            [cx - mr_x, cy + int(r * 0.14), cx + mr_x, cy + int(r * 0.14) + mr_y * 2],
            outline=color,
            width=lw,
        )

    elif emotion == "fear":
        # Worried wide eyes + wavy trembling mouth
        for sign in (-1, 1):
            ex = cx + sign * eye_dx
            draw.ellipse(
                [ex - eye_r - 1, eye_y - eye_r - 1, ex + eye_r + 1, eye_y + eye_r + 1],
                outline=color,
                width=lw,
            )
            draw.ellipse([ex - 1, eye_y - 1, ex + 1, eye_y + 1], fill=color)
        pts = [
            (cx - int(r * 0.42), cy + int(r * 0.34)),
            (cx - int(r * 0.20), cy + int(r * 0.22)),
            (cx, cy + int(r * 0.36)),
            (cx + int(r * 0.20), cy + int(r * 0.22)),
            (cx + int(r * 0.42), cy + int(r * 0.34)),
        ]
        draw.line(pts, fill=color, width=lw)

    elif emotion == "disgust":
        # Scrunched X/> < eyes + wrinkled wavy mouth
        draw.line([cx - eye_dx - 5, eye_y - 4, cx - eye_dx + 4, eye_y], fill=color, width=lw)
        draw.line([cx - eye_dx - 5, eye_y + 4, cx - eye_dx + 4, eye_y], fill=color, width=lw)
        draw.line([cx + eye_dx + 5, eye_y - 4, cx + eye_dx - 4, eye_y], fill=color, width=lw)
        draw.line([cx + eye_dx + 5, eye_y + 4, cx + eye_dx - 4, eye_y], fill=color, width=lw)
        pts = [
            (cx - int(r * 0.40), cy + int(r * 0.32)),
            (cx - int(r * 0.14), cy + int(r * 0.20)),
            (cx + int(r * 0.14), cy + int(r * 0.36)),
            (cx + int(r * 0.40), cy + int(r * 0.24)),
        ]
        draw.line(pts, fill=color, width=lw)

    else:  # neutral
        for sign in (-1, 1):
            ex = cx + sign * eye_dx
            draw.ellipse([ex - eye_r, eye_y - eye_r, ex + eye_r, eye_y + eye_r], fill=color)
        mw = int(r * 0.38)
        draw.line([cx - mw, cy + int(r * 0.30), cx + mw, cy + int(r * 0.30)], fill=color, width=lw)


def _rounded_image(bgr_img: np.ndarray, width: int, height: int, radius: int) -> Image.Image:
    """Fit BGR image to (width, height) cleanly and apply rounded corner mask."""
    h, w = bgr_img.shape[:2]
    scale = max(width / max(w, 1), height / max(h, 1))
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(bgr_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    # Center crop
    y0 = max(0, (new_h - height) // 2)
    x0 = max(0, (new_w - width) // 2)
    cropped = resized[y0 : y0 + height, x0 : x0 + width]
    rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb).convert("RGBA")

    mask = Image.new("L", (width, height), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.rounded_rectangle([0, 0, width - 1, height - 1], radius=radius, fill=255)
    pil.putalpha(mask)
    return pil


def _normalize_acts(arr: np.ndarray) -> np.ndarray:
    """Normalize a 1D activation vector into [0, 1] for visual glow."""
    a = np.asarray(arr, dtype=np.float32).flatten()
    if a.size == 0:
        return a
    lo, hi = float(a.min()), float(a.max())
    if hi - lo < 1e-5:
        return np.full_like(a, 0.35)
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0)


class ModernUI:
    """
    Renders the 3-column modern dark dashboard:
      Left:   Webcam + Dynamic Color-Changing Face Mesh
      Center: Live Neural Network (Real CNN Activations & Trained Weights -> 7 Output Classes)
      Right:  Cat Meme Display
      Bottom: 7 Circular Emotion Progress Ring Icons
    """

    WIDTH = 1280
    HEIGHT = 720
    TOP_Y = 58
    CARD_H = 440
    CAM_W = 550
    NN_W = 344
    MEME_W = 314
    LEFT_X = 20
    NN_X = 586
    RIGHT_X = 946
    DOCK_Y = 518
    DOCK_H = 182

    SHORT_LABELS = {
        "angry": "ANG",
        "disgust": "DIS",
        "fear": "FEA",
        "happy": "JOY",
        "neutral": "CLM",
        "sad": "SAD",
        "surprise": "SUR",
    }

    def __init__(self, dense_to_out_weights: np.ndarray | None = None) -> None:
        self.font_title = _load_font(18, bold=True)
        self.font_card_title = _load_font(13, bold=True)
        self.font_sub = _load_font(12, bold=False)
        self.font_tiny = _load_font(10, bold=True)
        self.font_badge = _load_font(14, bold=True)
        self.font_label = _load_font(13, bold=True)
        self.font_pct = _load_font(12, bold=False)

        self._smooth_color: tuple[float, float, float] = tuple(
            float(c) for c in config.EMOTION_COLORS_RGB["neutral"]
        )
        self._smooth_probs = np.zeros(len(config.EMOTIONS), dtype=np.float32)
        self._smooth_probs[config.EMOTIONS.index("neutral")] = 1.0

        # Smoothly animated real CNN hidden layer activations (Conv1, Conv2, Conv3, Dense)
        self._smooth_layers: list[np.ndarray] = [
            np.full(6, 0.3, dtype=np.float32),
            np.full(8, 0.3, dtype=np.float32),
            np.full(8, 0.3, dtype=np.float32),
            np.full(8, 0.3, dtype=np.float32),
        ]

        # Real trained Dense(8) -> Output(7) weight matrix (normalized to [-1, 1] for visual strength)
        if dense_to_out_weights is not None and dense_to_out_weights.shape == (8, len(config.EMOTIONS)):
            max_abs = float(np.max(np.abs(dense_to_out_weights))) + 1e-6
            self._w_out = (dense_to_out_weights / max_abs).astype(np.float32)
        else:
            rng = np.random.default_rng(42)
            self._w_out = rng.uniform(-1.0, 1.0, size=(8, len(config.EMOTIONS))).astype(np.float32)

        self._start_time = time.monotonic()

    def update_animations(
        self,
        active_emotion: str,
        probs: np.ndarray | None,
        layer_acts: list[np.ndarray] | None = None,
    ) -> tuple[int, int, int]:
        """Smoothly ease accent color, circular progress values, and NN layer activations."""
        target_rgb = config.EMOTION_COLORS_RGB.get(active_emotion, (203, 213, 225))
        self._smooth_color = lerp_color(self._smooth_color, target_rgb, 0.18)

        if probs is not None:
            self._smooth_probs = self._smooth_probs * 0.72 + probs.astype(np.float32) * 0.28
        else:
            fallback = np.zeros(len(config.EMOTIONS), dtype=np.float32)
            if active_emotion in config.EMOTIONS:
                fallback[config.EMOTIONS.index(active_emotion)] = 1.0
            self._smooth_probs = self._smooth_probs * 0.85 + fallback * 0.15

        if layer_acts is not None and len(layer_acts) == 4:
            for i in range(4):
                normed = _normalize_acts(layer_acts[i])
                if normed.shape == self._smooth_layers[i].shape:
                    self._smooth_layers[i] = self._smooth_layers[i] * 0.65 + normed * 0.35

        return (
            int(round(self._smooth_color[0])),
            int(round(self._smooth_color[1])),
            int(round(self._smooth_color[2])),
        )

    def _draw_neural_network_panel(
        self,
        draw: ImageDraw.ImageDraw,
        x0: int,
        y0: int,
        w: int,
        h: int,
        active_emotion: str,
        accent_rgb: tuple[int, int, int],
    ) -> None:
        """Render the live Neural Network with real CNN activations, trained weights, and glowing output classes."""
        # Card background & border
        draw.rounded_rectangle(
            [x0, y0, x0 + w, y0 + h],
            radius=18,
            fill=(14, 19, 31, 255),
            outline=(*CARD_BORDER, 255),
            width=2,
        )

        # Header inside NN card (Inside Out Headquarters Neural Core)
        draw.text((x0 + 16, y0 + 12), "HEADQUARTERS NEURAL CORE", font=self.font_card_title, fill=(*TEXT_PRIMARY, 255))
        draw.text(
            (x0 + 16, y0 + 30),
            "Memory Pathways  x  Trained CNN Weights",
            font=self.font_sub,
            fill=(*TEXT_MUTED, 255),
        )

        # Layer layout: Conv1(6) -> Conv2(8) -> Conv3(8) -> Dense(8) -> Output(7)
        layer_names = ["Conv1", "Conv2", "Conv3", "Dense", "Output"]
        layers_vals = [
            self._smooth_layers[0],
            self._smooth_layers[1],
            self._smooth_layers[2],
            self._smooth_layers[3],
            self._smooth_probs,
        ]
        col_xs = [
            x0 + 28,
            x0 + 88,
            x0 + 148,
            x0 + 208,
            x0 + 270,
        ]
        top_pad = y0 + 68
        bot_pad = y0 + h - 38
        usable_h = bot_pad - top_pad

        # Compute (cx, cy) for every neuron in all 5 columns
        node_pos: list[list[tuple[int, int]]] = []
        for col_idx, vals in enumerate(layers_vals):
            n = len(vals)
            cx = col_xs[col_idx]
            pts = []
            for j in range(n):
                cy = int(top_pad + (j + 0.5) * (usable_h / n))
                pts.append((cx, cy))
            node_pos.append(pts)

        phase = (time.monotonic() - self._start_time) * 1.4  # Smooth signal pulse animation

        # 1. Draw hidden-to-hidden synapses (Conv1->Conv2->Conv3->Dense)
        for l_idx in range(3):
            src_pts = node_pos[l_idx]
            dst_pts = node_pos[l_idx + 1]
            src_vals = layers_vals[l_idx]
            dst_vals = layers_vals[l_idx + 1]

            for i, (sx, sy) in enumerate(src_pts):
                for j, (dx, dy) in enumerate(dst_pts):
                    strength = float(src_vals[i] * dst_vals[j])
                    if strength < 0.16:
                        continue
                    alpha = int(30 + strength * 135)
                    line_col = (
                        int(65 + (accent_rgb[0] - 65) * strength),
                        int(85 + (accent_rgb[1] - 85) * strength),
                        int(120 + (accent_rgb[2] - 120) * strength),
                        alpha,
                    )
                    draw.line([(sx, sy), (dx, dy)], fill=line_col, width=1 if strength < 0.6 else 2)

                    # Animated traveling signal pulse on strongest pathways
                    if strength > 0.58:
                        t = (phase + (i * 0.19 + j * 0.13)) % 1.0
                        px = int(sx + (dx - sx) * t)
                        py = int(sy + (dy - sy) * t)
                        draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=(*accent_rgb, 210))

        # 2. Draw Dense(8) -> Output(7) synapses using REAL TRAINED WEIGHTS!
        dense_pts = node_pos[3]
        out_pts = node_pos[4]
        dense_vals = layers_vals[3]
        out_vals = layers_vals[4]
        active_idx = config.EMOTIONS.index(active_emotion) if active_emotion in config.EMOTIONS else 0

        for i, (sx, sy) in enumerate(dense_pts):
            for j, (dx, dy) in enumerate(out_pts):
                w_val = float(self._w_out[i, j])  # Real trained weight in [-1, 1]
                contrib = float(dense_vals[i]) * abs(w_val) * (0.35 + 0.65 * float(out_vals[j]))
                if contrib < 0.08 and j != active_idx:
                    continue

                ecolor = config.EMOTION_COLORS_RGB.get(config.EMOTIONS[j], (203, 213, 225))
                if w_val >= 0:
                    # Excitatory trained weight -> lights up in that class's color
                    alpha = int(min(240, 35 + contrib * 280))
                    col = (*ecolor, alpha)
                    width = 2 if (j == active_idx and contrib > 0.20) else 1
                else:
                    # Inhibitory trained weight -> subtle muted slate
                    alpha = int(min(90, 20 + contrib * 90))
                    col = (90, 105, 130, alpha)
                    width = 1

                draw.line([(sx, sy), (dx, dy)], fill=col, width=width)

                # Signal pulse flowing directly into the winning emotion class!
                if j == active_idx and w_val > 0 and contrib > 0.16:
                    t = (phase * 1.15 + i * 0.14) % 1.0
                    px = int(sx + (dx - sx) * t)
                    py = int(sy + (dy - sy) * t)
                    draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(*ecolor, 240))

        # 3. Draw hidden layer neuron nodes (Conv1, Conv2, Conv3, Dense)
        for l_idx in range(4):
            for j, (cx, cy) in enumerate(node_pos[l_idx]):
                act = float(layers_vals[l_idx][j])
                r = 6 if act < 0.65 else 7
                if act > 0.45:
                    glow_r = r + int(act * 5)
                    draw.ellipse(
                        [cx - glow_r, cy - glow_r, cx + glow_r, cy + glow_r],
                        fill=(*accent_rgb, int(act * 65)),
                    )
                fill_col = (
                    int(28 + (accent_rgb[0] - 28) * act),
                    int(38 + (accent_rgb[1] - 38) * act),
                    int(58 + (accent_rgb[2] - 58) * act),
                    255,
                )
                draw.ellipse(
                    [cx - r, cy - r, cx + r, cy + r],
                    fill=fill_col,
                    outline=(*accent_rgb, int(90 + act * 165)),
                    width=1,
                )

        # 4. Draw Output Class Nodes (7 Emotions lighting up by their final probability!)
        for j, (cx, cy) in enumerate(out_pts):
            emotion = config.EMOTIONS[j]
            prob = float(np.clip(out_vals[j], 0.0, 1.0))
            ecolor = config.EMOTION_COLORS_RGB.get(emotion, (203, 213, 225))
            is_winner = j == active_idx

            # Glowing halo proportional to output probability
            if prob > 0.08 or is_winner:
                halo_r = 10 + int(prob * 11)
                draw.ellipse(
                    [cx - halo_r, cy - halo_r, cx + halo_r, cy + halo_r],
                    fill=(*ecolor, int(30 + prob * 95)),
                )

            r = 10 if is_winner else 8
            core_fill = (
                int(22 + (ecolor[0] - 22) * (0.25 + 0.75 * prob)),
                int(30 + (ecolor[1] - 30) * (0.25 + 0.75 * prob)),
                int(46 + (ecolor[2] - 46) * (0.25 + 0.75 * prob)),
                255,
            )
            draw.ellipse(
                [cx - r, cy - r, cx + r, cy + r],
                fill=core_fill,
                outline=(*ecolor, 255 if is_winner else int(90 + prob * 165)),
                width=2 if is_winner else 1,
            )
            # Bright white center spark when highly activated
            if prob > 0.40:
                draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(255, 255, 255, int(prob * 230)))

            # Class label & percentage to the right of each output neuron
            short = self.SHORT_LABELS.get(emotion, emotion[:3].upper())
            label_str = f"{short} {int(round(prob * 100)):2d}%"
            draw.text(
                (cx + 15, cy - 7),
                label_str,
                font=self.font_tiny,
                fill=(*(ecolor if is_winner else TEXT_MUTED), 255),
            )

        # Layer column names along bottom of NN card
        for col_idx, name in enumerate(layer_names):
            cx = col_xs[col_idx]
            tb = draw.textbbox((0, 0), name, font=self.font_tiny)
            tw = tb[2] - tb[0]
            draw.text((cx - tw // 2, y0 + h - 22), name, font=self.font_tiny, fill=(*TEXT_MUTED, 255))

    def render(
        self,
        webcam_bgr: np.ndarray,
        meme_bgr: np.ndarray,
        active_emotion: str,
        accent_rgb: tuple[int, int, int],
        muted: bool,
        mesh_enabled: bool,
        demo_mode: bool = False,
        theme_label: str = "INSIDE OUT",
    ) -> np.ndarray:
        canvas = Image.new("RGBA", (self.WIDTH, self.HEIGHT), (*BG_DARK, 255))
        draw = ImageDraw.Draw(canvas)

        # --- Top Header Bar (Inside Out Memory Orbs + Title) ---
        orb_x = 28
        orb_cy = 28
        for orb_col in HEADQUARTERS_ORBS:
            draw.ellipse([orb_x - 6, orb_cy - 6, orb_x + 6, orb_cy + 6], fill=(*orb_col, 240))
            # Tiny glassy specular shine on each memory orb
            draw.ellipse([orb_x - 3, orb_cy - 4, orb_x, orb_cy - 1], fill=(255, 255, 255, 190))
            orb_x += 16
        draw.text((orb_x + 8, 16), "INSIDE OUT", font=self.font_title, fill=(*TEXT_PRIMARY, 255))
        draw.text((orb_x + 122, 20), "EMOTION HEADQUARTERS", font=self.font_sub, fill=(*accent_rgb, 240))

        mode_text = "DEMO (1-7)" if demo_mode else f"{theme_label} (T)"
        sound_text = "MUTED (M)" if muted else "SOUND ON (M)"
        mesh_text = "BOX ON (L)" if mesh_enabled else "BOX OFF (L)"
        pills = [
            (mode_text, accent_rgb),
            (mesh_text, (148, 163, 184)),
            (sound_text, (255, 107, 107) if muted else (74, 222, 128)),
            ("FULL (F)", (148, 163, 184)),
            ("QUIT (Q)", (148, 163, 184)),
        ]
        rx = self.WIDTH - 20
        for label, pcolor in reversed(pills):
            tb = draw.textbbox((0, 0), label, font=self.font_sub)
            pw = (tb[2] - tb[0]) + 20
            ph = 26
            px = rx - pw
            py = 15
            draw.rounded_rectangle(
                [px, py, px + pw, py + ph],
                radius=13,
                fill=(*CARD_BG, 255),
                outline=(*pcolor, 160),
                width=1,
            )
            draw.text((px + 10, py + 5), label, font=self.font_sub, fill=(*pcolor, 255))
            rx = px - 8

        # --- Left Card: Wide Webcam + Dynamic Face Boxes ---
        draw.rounded_rectangle(
            [self.LEFT_X - 2, self.TOP_Y - 2, self.LEFT_X + self.CAM_W + 2, self.TOP_Y + self.CARD_H + 2],
            radius=18,
            fill=(*CARD_BG, 255),
            outline=(*CARD_BORDER, 255),
            width=2,
        )
        cam_img = _rounded_image(webcam_bgr, self.CAM_W, self.CARD_H, radius=16)
        canvas.alpha_composite(cam_img, (self.LEFT_X, self.TOP_Y))

        # --- Center Card: Live Neural Network ---
        self._draw_neural_network_panel(
            draw,
            self.NN_X,
            self.TOP_Y,
            self.NN_W,
            self.CARD_H,
            active_emotion,
            accent_rgb,
        )

        # --- Right Card: Cat Meme with Active Emotion Accent Border ---
        draw.rounded_rectangle(
            [self.RIGHT_X - 3, self.TOP_Y - 3, self.RIGHT_X + self.MEME_W + 3, self.TOP_Y + self.CARD_H + 3],
            radius=19,
            fill=(*CARD_BG, 255),
            outline=(*accent_rgb, 215),
            width=3,
        )
        meme_img = _rounded_image(meme_bgr, self.MEME_W, self.CARD_H, radius=16)
        canvas.alpha_composite(meme_img, (self.RIGHT_X, self.TOP_Y))

        active_idx = config.EMOTIONS.index(active_emotion) if active_emotion in config.EMOTIONS else 0
        active_pct = int(round(float(self._smooth_probs[active_idx]) * 100))
        active_display = config.EMOTION_DISPLAY_NAMES.get(active_emotion, active_emotion)
        cat_label = f"{active_display.upper()}  {active_pct}%"
        tb = draw.textbbox((0, 0), cat_label, font=self.font_badge)
        cw = (tb[2] - tb[0]) + 26
        ch = 30
        cx0 = self.RIGHT_X + 14
        cy0 = self.TOP_Y + self.CARD_H - ch - 14
        draw.rounded_rectangle(
            [cx0, cy0, cx0 + cw, cy0 + ch],
            radius=15,
            fill=(11, 15, 23, 215),
            outline=(*accent_rgb, 230),
            width=2,
        )
        draw.text((cx0 + 13, cy0 + 6), cat_label, font=self.font_badge, fill=(*accent_rgb, 255))

        # --- Bottom Dock: 7 Circular Emotion Progress Ring Icons ---
        draw.rounded_rectangle(
            [self.LEFT_X, self.DOCK_Y, self.WIDTH - self.LEFT_X, self.DOCK_Y + self.DOCK_H],
            radius=18,
            fill=(*CARD_BG, 255),
            outline=(*CARD_BORDER, 255),
            width=1,
        )

        num = len(config.EMOTIONS)
        dock_w = self.WIDTH - self.LEFT_X * 2
        slot_w = dock_w / num
        ring_r = 38
        ring_cy = self.DOCK_Y + 68

        for idx, emotion in enumerate(config.EMOTIONS):
            cx = int(self.LEFT_X + slot_w * (idx + 0.5))
            prob = float(np.clip(self._smooth_probs[idx], 0.0, 1.0))
            ecolor = config.EMOTION_COLORS_RGB.get(emotion, (203, 213, 225))
            is_active = emotion == active_emotion

            if is_active:
                draw.ellipse(
                    [cx - ring_r - 8, ring_cy - ring_r - 8, cx + ring_r + 8, ring_cy + ring_r + 8],
                    fill=(*ecolor, 36),
                )

            # Inside Out Memory Orb glassy core
            orb_tint = (
                int(18 + (ecolor[0] - 18) * (0.22 if is_active else 0.09)),
                int(21 + (ecolor[1] - 21) * (0.22 if is_active else 0.09)),
                int(42 + (ecolor[2] - 42) * (0.22 if is_active else 0.09)),
                255,
            )
            draw.ellipse(
                [cx - ring_r + 4, ring_cy - ring_r + 4, cx + ring_r - 4, ring_cy + ring_r - 4],
                fill=orb_tint,
            )
            # Subtle Memory Orb top-left glass reflection
            draw.ellipse(
                [cx - ring_r + 11, ring_cy - ring_r + 9, cx - ring_r + 23, ring_cy - ring_r + 17],
                fill=(255, 255, 255, 42 if is_active else 22),
            )

            ring_box = [cx - ring_r, ring_cy - ring_r, cx + ring_r, ring_cy + ring_r]
            draw.ellipse(ring_box, outline=(*TRACK_RING, 255), width=6)

            sweep = prob * 360.0
            if sweep >= 2.0:
                draw.arc(
                    ring_box,
                    start=-90,
                    end=-90 + sweep,
                    fill=(*ecolor, 255),
                    width=6,
                )
                end_rad = math.radians(-90 + sweep)
                cap_r = ring_r - 3
                cap_x = cx + int(round(math.cos(end_rad) * cap_r))
                cap_y = ring_cy + int(round(math.sin(end_rad) * cap_r))
                draw.ellipse([cap_x - 3, cap_y - 3, cap_x + 3, cap_y + 3], fill=(*ecolor, 255))

            icon_color = ecolor if (is_active or prob > 0.25) else TEXT_MUTED
            _draw_emotion_icon(draw, emotion, cx, ring_cy, int(ring_r * 0.56), icon_color)

            name_str = config.EMOTION_DISPLAY_NAMES.get(emotion, emotion.capitalize())
            nb = draw.textbbox((0, 0), name_str, font=self.font_label)
            nw = nb[2] - nb[0]
            draw.text(
                (cx - nw // 2, ring_cy + ring_r + 12),
                name_str,
                font=self.font_label,
                fill=(*(ecolor if is_active else TEXT_PRIMARY), 255),
            )

            pct_str = f"{int(round(prob * 100))}%"
            pb = draw.textbbox((0, 0), pct_str, font=self.font_pct)
            pw = pb[2] - pb[0]
            draw.text(
                (cx - pw // 2, ring_cy + ring_r + 31),
                pct_str,
                font=self.font_pct,
                fill=(*(TEXT_PRIMARY if is_active else TEXT_MUTED), 255),
            )

        return cv2.cvtColor(np.array(canvas.convert("RGB")), cv2.COLOR_RGB2BGR)
