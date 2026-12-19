"""
Configuration for the Cat Meme Facial Emotion Recognition (CNN) project.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Directories
DATA_DIR = BASE_DIR / "data" / "fer2013"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
ASSETS_DIR = BASE_DIR / "assets"
MEMES_DIR = ASSETS_DIR / "inside_out" / "memes"
SOUNDS_DIR = ASSETS_DIR / "inside_out" / "sounds"

# Theme packs (press 'T' live in the app to switch between Inside Out & Cat Memes!)
THEME_PACKS = [
    {
        "id": "inside_out",
        "label": "INSIDE OUT",
        "memes_dir": ASSETS_DIR / "inside_out" / "memes",
        "sounds_dir": ASSETS_DIR / "inside_out" / "sounds",
    },
    {
        "id": "cats",
        "label": "CAT MEMES",
        "memes_dir": ASSETS_DIR / "cats" / "memes",
        "sounds_dir": ASSETS_DIR / "cats" / "sounds",
    },
]

# Model paths
MODEL_PATH = MODELS_DIR / "emotion_cnn.keras"
FACE_LANDMARKER_PATH = MODELS_DIR / "face_landmarker.task"

# Image & training settings (FER-2013 standard is 48x48 grayscale)
IMG_SIZE = 48
IMG_SHAPE = (IMG_SIZE, IMG_SIZE, 1)
BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 1e-3

# The 7 standard FER-2013 emotion classes (alphabetical order matches keras image_dataset_from_directory)
EMOTIONS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
]

# Optional fallback mapping if you only provide memes/sounds for a subset of emotions.
# For example, if you don't add a 'disgust' meme, it falls back to 'angry'.
EMOTION_FALLBACK = {
    "disgust": "angry",
    "fear": "surprise",
}

# Supported file extensions for cat memes and sounds
IMAGE_EXTENSIONS = (".gif", ".png", ".jpg", ".jpeg", ".webp")
SOUND_EXTENSIONS = (".mp3", ".wav", ".ogg")

# Live app smoothing & audio controls
SMOOTHING_WINDOW = 6        # Number of recent frames to average predictions over
STABLE_FRAMES_REQUIRED = 4  # Consecutive frames of a new emotion before switching meme/sound
SOUND_COOLDOWN_SEC = 3.0    # Minimum seconds between replaying sounds
CONFIDENCE_THRESHOLD = 0.30 # Minimum confidence to accept a prediction

# Per-emotion sensitivity multipliers to calibrate subtle expressions (e.g. sad vs neutral)
EMOTION_BOOST = {
    "angry": 1.0,
    "disgust": 1.0,
    "fear": 1.15,
    "happy": 1.0,
    "neutral": 0.85,
    "sad": 1.45,
    "surprise": 1.0,
}

# Inside Out inspired signature RGB colors & display names for each emotion
EMOTION_COLORS_RGB = {
    "happy": (255, 217, 61),      # Joy — Radiant Gold
    "sad": (74, 144, 255),        # Sadness — Pixar Cobalt Blue
    "angry": (255, 68, 68),       # Anger — Fiery Red
    "surprise": (255, 140, 66),   # Surprise / Anxiety — Electric Orange
    "fear": (178, 102, 255),      # Fear — Nervous Violet
    "disgust": (82, 224, 108),    # Disgust — Sassy Emerald Green
    "neutral": (199, 210, 254),   # Calm / Headquarters — Starlight Lavender
}

EMOTION_DISPLAY_NAMES = {
    "happy": "Joy",
    "sad": "Sadness",
    "angry": "Anger",
    "surprise": "Surprise",
    "fear": "Fear",
    "disgust": "Disgust",
    "neutral": "Calm",
}
