"""
Live Cat-Meme Facial Emotion Recognition App (Modern UI + Dynamic Face Mesh).

Detects your face and 478 facial landmarks in real time, predicts your emotion
with the trained CNN (TFLite XNNPACK), renders a dynamic color-changing geometric
facial mesh + floating emotion badge, displays the matching Cat Meme + sound,
and shows 7 circular progress ring emotion gauges at the bottom!

Controls:
    Q / ESC : Quit
    M       : Mute / Unmute cat sounds
    L       : Toggle dynamic geometric face mesh overlay
    1 - 7   : In --demo mode, manually trigger emotions to preview memes & sounds

Usage:
    python app.py                  # Live webcam mode
    python app.py --camera 1       # Select specific camera (e.g. Iriun Webcam)
    python app.py --demo           # Preview memes & sounds with keys 1-7
    python app.py --image face.jpg # Test on a single image file
"""
from __future__ import annotations

import argparse
import os
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageSequence

import config
from ui_renderer import ModernUI, draw_dynamic_face_box

try:
    import pygame
except ImportError:
    pygame = None

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
except ImportError:
    mp = None
    mp_python = None
    mp_vision = None


class MemeAsset:
    """Holds one or more BGR frames (supports both static images and animated GIFs)."""

    def __init__(self, frames: list[np.ndarray], frame_durations_ms: list[int]) -> None:
        self.frames = frames
        self.durations_ms = frame_durations_ms
        self._index = 0
        self._last_switch = time.monotonic()

    def get_frame(self) -> np.ndarray:
        if len(self.frames) == 1:
            return self.frames[0]

        now = time.monotonic()
        elapsed_ms = (now - self._last_switch) * 1000.0
        if elapsed_ms >= self.durations_ms[self._index]:
            self._index = (self._index + 1) % len(self.frames)
            self._last_switch = now
        return self.frames[self._index]


def fit_to_canvas(bgr_img: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize image preserving aspect ratio and center on a dark canvas."""
    h, w = bgr_img.shape[:2]
    scale = min(width / max(w, 1), height / max(h, 1))
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(bgr_img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.full((height, width, 3), 18, dtype=np.uint8)
    y_off = (height - new_h) // 2
    x_off = (width - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return canvas


def make_placeholder_meme(emotion: str, width: int, height: int) -> MemeAsset:
    """Create a clean placeholder card when a cat meme image hasn't been added yet."""
    canvas = np.full((height, width, 3), 24, dtype=np.uint8)
    cv2.rectangle(canvas, (16, 16), (width - 16, height - 16), (90, 90, 90), 2)
    cv2.putText(
        canvas,
        f"Cat Meme: {emotion.upper()}",
        (36, height // 2 - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 220, 120),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Add assets/memes/{emotion}.jpg (or .png/.gif)",
        (36, height // 2 + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )
    return MemeAsset([canvas], [1000])


def find_asset_file(directory: Path, stem: str, extensions: tuple[str, ...]) -> Path | None:
    """Find a file matching `<stem><ext>` (case-insensitive) in directory."""
    if not directory.exists():
        return None
    target = stem.lower()
    for path in directory.iterdir():
        if path.is_file() and path.stem.lower() == target and path.suffix.lower() in extensions:
            return path
    return None


def load_meme_file(path: Path, width: int, height: int) -> MemeAsset:
    """Load a static image or animated GIF into a MemeAsset."""
    with Image.open(path) as img:
        frames: list[np.ndarray] = []
        durations: list[int] = []
        for frame in ImageSequence.Iterator(img):
            rgb = np.array(frame.convert("RGB"))
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            frames.append(fit_to_canvas(bgr, width, height))
            duration = int(frame.info.get("duration", 100))
            durations.append(max(duration, 40))
    return MemeAsset(frames, durations)


class CatMemeLibrary:
    """Loads and serves multi-theme GIFs and sounds (Inside Out <-> Cat Memes via 'T' key)."""

    def __init__(self, panel_width: int = 314, panel_height: int = 440) -> None:
        self.panel_width = panel_width
        self.panel_height = panel_height
        self.packs: list[dict] = []
        self.active_pack_idx = 0
        self.sound_enabled = False
        self.muted = False
        self._last_sound_time = 0.0
        self._last_sound_emotion: str | None = None

        self._init_audio()
        self._load_all_packs()

    @property
    def active_theme_label(self) -> str:
        return self.packs[self.active_pack_idx]["label"] if self.packs else "INSIDE OUT"

    @property
    def memes(self) -> dict[str, MemeAsset]:
        return self.packs[self.active_pack_idx]["memes"]

    @property
    def sounds(self) -> dict[str, object]:
        return self.packs[self.active_pack_idx]["sounds"]

    def _init_audio(self) -> None:
        if pygame is None:
            print("[WARN] pygame is not installed; sound playback disabled.")
            return
        try:
            pygame.mixer.init()
            self.sound_enabled = True
        except Exception as exc:
            print(f"[WARN] Could not initialize audio mixer: {exc}")

    def _resolve_file(self, directory: Path, emotion: str, extensions: tuple[str, ...]) -> Path | None:
        found = find_asset_file(directory, emotion, extensions)
        if found is not None:
            return found
        fallback = config.EMOTION_FALLBACK.get(emotion)
        if fallback:
            return find_asset_file(directory, fallback, extensions)
        return None

    def _load_single_pack(self, pack_cfg: dict) -> dict:
        memes: dict[str, MemeAsset] = {}
        sounds: dict[str, object] = {}
        memes_dir: Path = pack_cfg["memes_dir"]
        sounds_dir: Path = pack_cfg["sounds_dir"]

        print(f"Loading theme pack [{pack_cfg['label']}]:")
        for emotion in config.EMOTIONS:
            meme_path = self._resolve_file(memes_dir, emotion, config.IMAGE_EXTENSIONS)
            if meme_path is not None:
                memes[emotion] = load_meme_file(meme_path, self.panel_width, self.panel_height)
                meme_status = meme_path.name
            else:
                memes[emotion] = make_placeholder_meme(emotion, self.panel_width, self.panel_height)
                meme_status = "PLACEHOLDER (missing)"

            sound_status = "none"
            if self.sound_enabled:
                sound_path = self._resolve_file(sounds_dir, emotion, config.SOUND_EXTENSIONS)
                if sound_path is not None:
                    try:
                        sounds[emotion] = pygame.mixer.Sound(str(sound_path))
                        sound_status = sound_path.name
                    except Exception as exc:
                        sound_status = f"error ({exc})"

            print(f"  {emotion:10s} -> gif: {meme_status:20s} | sound: {sound_status}")

        return {"id": pack_cfg["id"], "label": pack_cfg["label"], "memes": memes, "sounds": sounds}

    def _load_all_packs(self) -> None:
        for pack_cfg in config.THEME_PACKS:
            if pack_cfg["memes_dir"].exists() or pack_cfg["sounds_dir"].exists():
                self.packs.append(self._load_single_pack(pack_cfg))
        if not self.packs:
            # Fallback if custom directories are missing
            self.packs.append(
                self._load_single_pack(
                    {
                        "id": "default",
                        "label": "INSIDE OUT",
                        "memes_dir": config.MEMES_DIR,
                        "sounds_dir": config.SOUNDS_DIR,
                    }
                )
            )

    def toggle_theme(self) -> str:
        """Switch live between Inside Out Characters and Cat Memes."""
        if len(self.packs) <= 1:
            return self.active_theme_label
        self.active_pack_idx = (self.active_pack_idx + 1) % len(self.packs)
        if self.sound_enabled:
            pygame.mixer.stop()
        self._last_sound_emotion = None
        print(f"[INFO] Switched theme to: {self.active_theme_label}")
        return self.active_theme_label

    def get_meme_frame(self, emotion: str) -> np.ndarray:
        asset = self.memes.get(emotion) or self.memes["neutral"]
        return asset.get_frame().copy()

    def play_sound(self, emotion: str, force: bool = False) -> None:
        if not self.sound_enabled or self.muted:
            return
        sound = self.sounds.get(emotion)
        if sound is None:
            return

        now = time.monotonic()
        if not force:
            same_emotion = emotion == self._last_sound_emotion
            if same_emotion and (now - self._last_sound_time) < config.SOUND_COOLDOWN_SEC:
                return

        pygame.mixer.stop()
        sound.play()
        self._last_sound_time = now
        self._last_sound_emotion = emotion

    def toggle_mute(self) -> None:
        self.muted = not self.muted
        if self.muted and self.sound_enabled:
            pygame.mixer.stop()


class EmotionPredictor:
    """Wraps MediaPipe FaceLandmarker (dynamic face mesh) + fast TFLite CNN."""

    def __init__(self, model_path: Path) -> None:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf

        viz_tflite_path = model_path.parent / "emotion_cnn_viz.tflite"
        tflite_path = model_path.with_suffix(".tflite")
        chosen_tflite = viz_tflite_path if viz_tflite_path.exists() else tflite_path

        self._tflite_interpreter = None
        self._in_index = 0
        self._out_indices: list[int] = []
        self._probs_out_pos = 0
        self._infer = None
        self.dense_to_out_weights: np.ndarray | None = None

        weights_npz = model_path.parent / "viz_weights.npz"
        if weights_npz.exists():
            try:
                self.dense_to_out_weights = np.load(weights_npz)["dense_to_out"]
                print(f"[INFO] Loaded real trained NN weights: {self.dense_to_out_weights.shape}")
            except Exception as exc:
                print(f"[WARN] Could not load viz_weights.npz: {exc}")

        if chosen_tflite.exists():
            print(f"[INFO] Loading fast TFLite model: {chosen_tflite.name}")
            interp = tf.lite.Interpreter(model_path=str(chosen_tflite), num_threads=4)
            interp.allocate_tensors()
            self._tflite_interpreter = interp
            in_details = interp.get_input_details()[0]
            self._in_index = in_details["index"]
            out_details = interp.get_output_details()
            self._out_indices = [d["index"] for d in out_details]
            # Locate which output tensor is the 7-class probability vector
            for pos, d in enumerate(out_details):
                if int(d["shape"][-1]) == len(config.EMOTIONS):
                    self._probs_out_pos = pos
                    break
            in_shape = in_details["shape"]
            self._in_h, self._in_w, self._in_c = int(in_shape[1]), int(in_shape[2]), int(in_shape[3])
            print(f"[INFO] Model input shape: {self._in_h}x{self._in_w}x{self._in_c} | outputs: {len(out_details)}")
        else:
            self._in_h, self._in_w, self._in_c = config.IMG_SIZE, config.IMG_SIZE, 1
            if not model_path.exists():
                raise FileNotFoundError(
                    f"Trained CNN model not found at '{model_path}'.\n"
                    f"Run 'python train_model.py' first, or run 'python app.py --demo' to preview memes."
                )
            try:
                self.model = tf.keras.models.load_model(model_path, compile=False)
            except (TypeError, ValueError):
                import tempfile
                import zipfile
                from train_model import build_cnn

                self.model = build_cnn(num_classes=len(config.EMOTIONS))
                with zipfile.ZipFile(model_path, "r") as zf:
                    with tempfile.NamedTemporaryFile(suffix=".weights.h5", delete=False) as tmp:
                        tmp.write(zf.read("model.weights.h5"))
                        tmp_path = tmp.name
                try:
                    self.model.load_weights(tmp_path)
                finally:
                    Path(tmp_path).unlink(missing_ok=True)
            self._infer = tf.function(lambda x: self.model(x, training=False))
            dummy = tf.zeros((1, config.IMG_SIZE, config.IMG_SIZE, 1), dtype=tf.float32)
            _ = self._infer(dummy)

        # Initialize MediaPipe FaceLandmarker for dynamic geometric mesh
        self.landmarker = None
        if mp is not None and config.FACE_LANDMARKER_PATH.exists():
            try:
                options = mp_vision.FaceLandmarkerOptions(
                    base_options=mp_python.BaseOptions(
                        model_asset_path=str(config.FACE_LANDMARKER_PATH)
                    ),
                    running_mode=mp_vision.RunningMode.IMAGE,
                    num_faces=2,
                    output_face_blendshapes=True,
                    min_face_detection_confidence=0.30,
                    min_face_presence_confidence=0.30,
                )
                self.landmarker = mp_vision.FaceLandmarker.create_from_options(options)
                print("[INFO] Loaded MediaPipe FaceLandmarker (up to 2 faces, glasses-friendly).")
            except Exception as exc:
                print(f"[WARN] Could not initialize MediaPipe FaceLandmarker: {exc}")

        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        self.prob_history: deque[np.ndarray] = deque(maxlen=config.SMOOTHING_WINDOW)
        self._boosts = np.array(
            [config.EMOTION_BOOST.get(e, 1.0) for e in config.EMOTIONS],
            dtype=np.float32,
        )

    @staticmethod
    def _blendshape_emotion_scores(bs: dict[str, float]) -> tuple[np.ndarray, float]:
        """
        Compute auxiliary emotion scores from MediaPipe's 52 facial muscle blendshapes.
        Tuned to be glasses-friendly: relies strongly on unobstructed lower-face muscles
        (mouth, lips, nose, jaw) while using brows/eyes as supporting cues.
        """
        g = bs.get
        brow_down = 0.5 * (g("browDownLeft", 0.0) + g("browDownRight", 0.0))
        brow_inner_up = g("browInnerUp", 0.0)
        brow_outer_up = 0.5 * (g("browOuterUpLeft", 0.0) + g("browOuterUpRight", 0.0))
        eye_wide = 0.5 * (g("eyeWideLeft", 0.0) + g("eyeWideRight", 0.0))
        eye_squint = 0.5 * (g("eyeSquintLeft", 0.0) + g("eyeSquintRight", 0.0))
        nose_sneer = max(g("noseSneerLeft", 0.0), g("noseSneerRight", 0.0))
        mouth_smile = 0.5 * (g("mouthSmileLeft", 0.0) + g("mouthSmileRight", 0.0))
        mouth_frown = 0.5 * (g("mouthFrownLeft", 0.0) + g("mouthFrownRight", 0.0))
        mouth_stretch = 0.5 * (g("mouthStretchLeft", 0.0) + g("mouthStretchRight", 0.0))
        mouth_upper_up = 0.5 * (g("mouthUpperUpLeft", 0.0) + g("mouthUpperUpRight", 0.0))
        mouth_shrug_upper = g("mouthShrugUpper", 0.0)
        mouth_shrug_lower = g("mouthShrugLower", 0.0)
        mouth_roll_lower = g("mouthRollLower", 0.0)
        mouth_pucker = g("mouthPucker", 0.0)
        mouth_funnel = g("mouthFunnel", 0.0)
        mouth_press = 0.5 * (g("mouthPressLeft", 0.0) + g("mouthPressRight", 0.0))
        jaw_open = g("jawOpen", 0.0)

        # Disgust: nose scrunch + upper lip raised/shrugged (100% unobstructed by glasses)
        disgust_raw = (
            2.80 * nose_sneer
            + 1.50 * mouth_upper_up
            + 0.75 * mouth_shrug_upper
            + 0.25 * eye_squint
            - 1.30 * mouth_smile
        )
        # Sad (glasses-friendly): strong lower-face cues (frown + lower lip pout/shrug/roll)
        # + brow_inner_up as a bonus when visible above frames
        sad_raw = (
            4.00 * mouth_frown
            + 1.30 * mouth_shrug_lower
            + 0.65 * mouth_roll_lower
            + 0.45 * mouth_pucker
            + 1.10 * brow_inner_up
            - 1.40 * mouth_smile
            - 0.75 * jaw_open
            - 0.60 * nose_sneer
        )
        # Fear (glasses-friendly): stretched tense mouth + slight jaw open + eyes/inner brows
        fear_raw = (
            1.75 * mouth_stretch
            + 1.50 * eye_wide
            + 1.15 * brow_inner_up
            + 0.45 * jaw_open
            - 1.00 * brow_down
            - 1.10 * mouth_smile
        )
        # Angry: furrowed brows + pressed lips (penalize nose_sneer -> disgust, mouth_stretch -> fear)
        angry_raw = (
            1.55 * brow_down
            + 1.05 * mouth_press
            + 0.30 * eye_squint
            - 1.40 * nose_sneer
            - 0.85 * eye_wide
            - 0.60 * mouth_frown
            - 1.10 * mouth_smile
        )
        happy_raw = 1.65 * mouth_smile - 0.60 * mouth_frown - 0.40 * brow_down
        surprise_raw = (
            1.45 * jaw_open
            + 0.85 * mouth_funnel
            + 0.95 * brow_outer_up
            + 0.75 * eye_wide
            - 0.80 * brow_down
            - 0.50 * mouth_frown
        )

        scores = {
            "angry": max(0.0, angry_raw),
            "disgust": max(0.0, disgust_raw),
            "fear": max(0.0, fear_raw),
            "happy": max(0.0, happy_raw),
            "sad": max(0.0, sad_raw),
            "surprise": max(0.0, surprise_raw),
            "neutral": 0.22,
        }
        peak_expr = max(
            scores["angry"],
            scores["disgust"],
            scores["fear"],
            scores["happy"],
            scores["sad"],
            scores["surprise"],
        )
        strength = float(np.clip((peak_expr - 0.22) / 0.60, 0.0, 1.0))

        arr = np.array([scores[e] ** 1.35 for e in config.EMOTIONS], dtype=np.float32)
        total = float(arr.sum())
        return (arr / total if total > 1e-6 else arr), strength

    def _predict_single_face(
        self,
        rgb: np.ndarray,
        gray: np.ndarray,
        face_box: tuple[int, int, int, int],
        blendshapes: dict[str, float] | None,
    ) -> tuple[np.ndarray | None, list[np.ndarray] | None]:
        """Run CNN + Blendshapes fusion on a single face bounding box."""
        x, y, fw, fh = face_box
        if self._in_c == 3:
            face_roi = rgb[y : y + fh, x : x + fw]
            if face_roi.size == 0:
                return None, None
            face_resized = cv2.resize(
                face_roi, (self._in_w, self._in_h), interpolation=cv2.INTER_AREA
            )
            input_tensor = face_resized.astype(np.float32)[None, :, :, :]
        else:
            face_roi = gray[y : y + fh, x : x + fw]
            if face_roi.size == 0:
                return None, None
            face_roi = self._clahe.apply(face_roi)
            face_resized = cv2.resize(
                face_roi, (self._in_w, self._in_h), interpolation=cv2.INTER_AREA
            )
            input_tensor = face_resized.astype(np.float32)[None, :, :, None]

        layer_acts: list[np.ndarray] | None = None
        if self._tflite_interpreter is not None:
            self._tflite_interpreter.set_tensor(self._in_index, input_tensor)
            self._tflite_interpreter.invoke()
            outputs = [
                self._tflite_interpreter.get_tensor(idx)[0].copy()
                for idx in self._out_indices
            ]
            probs = outputs[self._probs_out_pos]
            if len(outputs) >= 5:
                hidden = [o for i, o in enumerate(outputs) if i != self._probs_out_pos]
                hidden_sorted = sorted(hidden, key=lambda a: (0 if a.size == 6 else 1))
                layer_acts = hidden_sorted[:4]
        else:
            probs = self._infer(input_tensor).numpy()[0]

        probs = probs * self._boosts
        probs = probs / np.maximum(probs.sum(), 1e-6)

        if blendshapes is not None:
            bs_probs, strength = self._blendshape_emotion_scores(blendshapes)
            bs_weight = 0.35 + 0.40 * strength
            probs = (1.0 - bs_weight) * probs + bs_weight * bs_probs
            probs = probs / np.maximum(probs.sum(), 1e-6)

        return probs, layer_acts

    def predict(
        self, bgr_frame: np.ndarray
    ) -> tuple[
        list[dict],
        np.ndarray | None,
        list[np.ndarray] | None,
    ]:
        """
        Detect up to 2 faces, classify each face's emotion independently, and pick
        the primary face (strongest non-neutral emotion, or largest face if all neutral)
        to drive the Cat Meme, Sound, Neural Network, and circular emotion rings.
        """
        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)

        detected_inputs: list[tuple[tuple[int, int, int, int], dict[str, float] | None]] = []

        if self.landmarker is not None:
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self.landmarker.detect(mp_img)
            if result.face_landmarks:
                for idx, raw_lm in enumerate(result.face_landmarks[:2]):
                    xs = [lm.x * w for lm in raw_lm]
                    ys = [lm.y * h for lm in raw_lm]
                    x1, x2 = int(max(0, min(xs))), int(min(w, max(xs)))
                    y1, y2 = int(max(0, min(ys))), int(min(h, max(ys)))
                    bw, bh = x2 - x1, y2 - y1
                    if bw >= 32 and bh >= 32:
                        pad_x, pad_y = int(bw * 0.08), int(bh * 0.10)
                        x1 = max(0, x1 - pad_x)
                        y1 = max(0, y1 - pad_y)
                        x2 = min(w, x2 + pad_x)
                        y2 = min(h, y2 + pad_y)
                        bs = None
                        if result.face_blendshapes and idx < len(result.face_blendshapes):
                            bs = {b.category_name: b.score for b in result.face_blendshapes[idx]}
                        detected_inputs.append(((x1, y1, x2 - x1, y2 - y1), bs))
        else:
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.2, minNeighbors=5, minSize=(48, 48)
            )
            sorted_faces = sorted(faces, key=lambda r: r[2] * r[3], reverse=True)[:2]
            for x, y, fw, fh in sorted_faces:
                detected_inputs.append(((int(x), int(y), int(fw), int(fh)), None))

        if not detected_inputs:
            return [], None, None

        face_results: list[dict] = []
        for box, bs in detected_inputs:
            probs, acts = self._predict_single_face(rgb, gray, box, bs)
            if probs is None:
                continue
            best_idx = int(np.argmax(probs))
            face_results.append(
                {
                    "box": box,
                    "emotion": config.EMOTIONS[best_idx],
                    "conf": float(probs[best_idx]),
                    "probs": probs,
                    "acts": acts,
                    "is_primary": False,
                }
            )

        if not face_results:
            return [], None, None

        # Option 1: Primary face = strongest non-neutral emotion (or largest face if all neutral)
        def _priority(item: dict) -> tuple[int, float, int]:
            is_non_neutral = 1 if item["emotion"] != "neutral" else 0
            area = item["box"][2] * item["box"][3]
            return (is_non_neutral, item["conf"], area)

        primary = max(face_results, key=_priority)
        primary["is_primary"] = True

        self.prob_history.append(primary["probs"])
        avg_probs = np.mean(self.prob_history, axis=0)
        return face_results, avg_probs, primary["acts"]

    def close(self) -> None:
        if self.landmarker is not None:
            self.landmarker.close()


class AsyncEmotionWorker:
    """Runs FaceLandmarker + CNN inference in a background thread so UI stays 30+ FPS."""

    def __init__(self, predictor: EmotionPredictor) -> None:
        self.predictor = predictor
        self._lock = threading.Lock()
        self._pending_frame: np.ndarray | None = None
        self._face_results: list[dict] = []
        self._probs: np.ndarray | None = None
        self._layer_acts: list[np.ndarray] | None = None
        self._result_seq = 0
        self._stop_event = threading.Event()
        self._frame_event = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit(self, frame: np.ndarray) -> None:
        with self._lock:
            self._pending_frame = frame.copy()
        self._frame_event.set()

    def get_latest(
        self,
    ) -> tuple[
        list[dict],
        np.ndarray | None,
        list[np.ndarray] | None,
        int,
    ]:
        with self._lock:
            return self._face_results, self._probs, self._layer_acts, self._result_seq

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            if not self._frame_event.wait(timeout=0.1):
                continue
            self._frame_event.clear()
            with self._lock:
                frame = self._pending_frame
                self._pending_frame = None
            if frame is None:
                continue
            face_results, probs, layer_acts = self.predictor.predict(frame)
            with self._lock:
                self._face_results = face_results
                self._probs = probs
                self._layer_acts = layer_acts
                self._result_seq += 1

    def stop(self) -> None:
        self._stop_event.set()
        self._frame_event.set()
        self._thread.join(timeout=1.5)
        self.predictor.close()


def open_camera(camera_index: int) -> cv2.VideoCapture:
    """Open webcam (DSHOW first for virtual/phone cams like Iriun, MSMF first for index 0)."""
    if os.name == "nt":
        os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
        if camera_index >= 1:
            backends = [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF), ("ANY", cv2.CAP_ANY)]
        else:
            backends = [("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW), ("ANY", cv2.CAP_ANY)]
    else:
        backends = [("ANY", cv2.CAP_ANY)]

    for name, backend in backends:
        cap = cv2.VideoCapture(camera_index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        for _ in range(5):
            ok, frame = cap.read()
            if ok and frame is not None:
                print(f"[INFO] Opened camera index {camera_index} using {name}.")
                return cap
        cap.release()
    raise RuntimeError(
        f"Could not open webcam (index {camera_index}). "
        f"Check camera connection or try --camera 1."
    )


def _show_responsive(window_name: str, dashboard: np.ndarray) -> None:
    """Scale dashboard cleanly to fill the current window size (including maximized/fullscreen)."""
    try:
        _, _, win_w, win_h = cv2.getWindowImageRect(window_name)
    except cv2.error:
        win_w, win_h = dashboard.shape[1], dashboard.shape[0]

    if win_w > 100 and win_h > 100 and (win_w != dashboard.shape[1] or win_h != dashboard.shape[0]):
        # Fill window cleanly without gray gaps
        interp = cv2.INTER_AREA if win_w < dashboard.shape[1] else cv2.INTER_LINEAR
        resized = cv2.resize(dashboard, (win_w, win_h), interpolation=interp)
        cv2.imshow(window_name, resized)
    else:
        cv2.imshow(window_name, dashboard)


def run_image_mode(image_path: Path, model_path: Path) -> None:
    """Run the CNN + modern UI on a single image file."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    predictor = EmotionPredictor(model_path)
    library = CatMemeLibrary()
    ui = ModernUI(dense_to_out_weights=predictor.dense_to_out_weights)

    face_results, probs, layer_acts = predictor.predict(img)
    predictor.close()

    emotion = "neutral"
    if probs is not None:
        best_idx = int(np.argmax(probs))
        emotion = config.EMOTIONS[best_idx]
        print(f"Detected {len(face_results)} face(s) | Primary: {emotion} ({float(probs[best_idx]) * 100:.1f}%)")
    else:
        print("No face detected; defaulting to 'neutral'.")

    library.play_sound(emotion, force=True)
    window_name = "Inside Out - Emotion Headquarters"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, ModernUI.WIDTH, ModernUI.HEIGHT)
    is_fullscreen = False
    annotated = img.copy()
    for fr in face_results:
        ecolor = config.EMOTION_COLORS_RGB.get(fr["emotion"], (203, 213, 225))
        annotated = draw_dynamic_face_box(
            annotated, fr["box"], ecolor, fr["emotion"], fr["conf"], is_primary=fr["is_primary"]
        )

    while True:
        accent = ui.update_animations(emotion, probs, layer_acts)
        meme_frame = library.get_meme_frame(emotion)
        dashboard = ui.render(
            webcam_bgr=annotated,
            meme_bgr=meme_frame,
            active_emotion=emotion,
            accent_rgb=accent,
            muted=library.muted,
            mesh_enabled=True,
            theme_label=library.active_theme_label,
        )
        _show_responsive(window_name, dashboard)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("m"):
            library.toggle_mute()
        elif key == ord("t"):
            library.toggle_theme()
            library.play_sound(emotion, force=True)
        elif key == ord("f"):
            is_fullscreen = not is_fullscreen
            cv2.setWindowProperty(
                window_name,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL,
            )

    cv2.destroyAllWindows()


def run_live_mode(model_path: Path, camera_index: int, demo_mode: bool) -> None:
    """Run live webcam mode with modern UI, dynamic face mesh, and circular emotion rings."""
    library = CatMemeLibrary()
    predictor = None if demo_mode else EmotionPredictor(model_path)
    ui = ModernUI(
        dense_to_out_weights=predictor.dense_to_out_weights if predictor is not None else None
    )
    worker = AsyncEmotionWorker(predictor) if predictor is not None else None

    cap = open_camera(camera_index)

    current_emotion = "neutral"
    candidate_emotion = "neutral"
    stable_count = 0
    last_processed_seq = 0
    mesh_enabled = True
    consecutive_failures = 0

    window_name = "Inside Out - Emotion Headquarters"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, ModernUI.WIDTH, ModernUI.HEIGHT)
    is_fullscreen = False
    if demo_mode:
        print("\nDEMO MODE: Press keys 1-7 to preview each emotion's cat meme & sound:")
        for idx, name in enumerate(config.EMOTIONS, start=1):
            print(f"  [{idx}] {name}")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                consecutive_failures += 1
                if consecutive_failures > 30:
                    print("[ERROR] Lost connection to webcam.")
                    break
                continue
            consecutive_failures = 0

            frame = cv2.flip(frame, 1)  # Mirror webcam for natural interaction
            face_results: list[dict] = []
            probs = None
            layer_acts = None

            if worker is not None:
                worker.submit(frame)
                face_results, probs, layer_acts, seq = worker.get_latest()
                if seq != last_processed_seq:
                    last_processed_seq = seq
                    if probs is not None:
                        best_idx = int(np.argmax(probs))
                        best_conf = float(probs[best_idx])
                        if best_conf >= config.CONFIDENCE_THRESHOLD:
                            predicted = config.EMOTIONS[best_idx]
                            if predicted == candidate_emotion:
                                stable_count += 1
                            else:
                                candidate_emotion = predicted
                                stable_count = 1

                            if (
                                stable_count >= config.STABLE_FRAMES_REQUIRED
                                and candidate_emotion != current_emotion
                            ):
                                current_emotion = candidate_emotion
                                library.play_sound(current_emotion)

            accent_rgb = ui.update_animations(current_emotion, probs, layer_acts)

            display_cam = frame
            if mesh_enabled and face_results:
                for fr in face_results:
                    f_emotion = current_emotion if fr["is_primary"] else fr["emotion"]
                    f_conf = (
                        float(ui._smooth_probs[config.EMOTIONS.index(current_emotion)])
                        if fr["is_primary"]
                        else fr["conf"]
                    )
                    f_color = accent_rgb if fr["is_primary"] else config.EMOTION_COLORS_RGB.get(f_emotion, (203, 213, 225))
                    display_cam = draw_dynamic_face_box(
                        display_cam,
                        fr["box"],
                        f_color,
                        f_emotion,
                        f_conf,
                        is_primary=fr["is_primary"],
                    )

            meme_frame = library.get_meme_frame(current_emotion)
            dashboard = ui.render(
                webcam_bgr=display_cam,
                meme_bgr=meme_frame,
                active_emotion=current_emotion,
                accent_rgb=accent_rgb,
                muted=library.muted,
                mesh_enabled=mesh_enabled,
                demo_mode=demo_mode,
                theme_label=library.active_theme_label,
            )
            _show_responsive(window_name, dashboard)

            key = cv2.waitKey(15) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("m"):
                library.toggle_mute()
            elif key == ord("l"):
                mesh_enabled = not mesh_enabled
            elif key == ord("t"):
                library.toggle_theme()
                library.play_sound(current_emotion, force=True)
            elif key == ord("f"):
                is_fullscreen = not is_fullscreen
                cv2.setWindowProperty(
                    window_name,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL,
                )
            elif demo_mode and ord("1") <= key <= ord("7"):
                idx = key - ord("1")
                if idx < len(config.EMOTIONS):
                    current_emotion = config.EMOTIONS[idx]
                    library.play_sound(current_emotion, force=True)
    finally:
        if worker is not None:
            worker.stop()
        cap.release()
        cv2.destroyAllWindows()
        if library.sound_enabled:
            pygame.mixer.quit()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inside Out - Emotion Headquarters (CNN)")
    parser.add_argument("--model", type=Path, default=config.MODEL_PATH, help="Path to trained model")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--demo", action="store_true", help="Preview memes & sounds with keys 1-7")
    parser.add_argument("--image", type=Path, default=None, help="Run on a single image file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.image is not None:
        run_image_mode(args.image, args.model)
    else:
        run_live_mode(args.model, args.camera, args.demo)


if __name__ == "__main__":
    main()
