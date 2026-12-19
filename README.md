# Inside Out — Emotion Headquarters
### Real-Time Facial Emotion Recognition Using Convolutional Neural Networks (CNN)

---

## 1. Executive Summary & Project Overview

**Inside Out — Emotion Headquarters** is a real-time **Artificial Neural Network (CNN)** desktop application inspired by Pixar's *Inside Out*. Instead of displaying plain text labels for facial expressions, the system captures live video from a webcam (supporting up to **2 people simultaneously**), classifies each person's facial emotion into 7 distinct classes, visualizes the **live internal CNN layer activations and trained output weights** inside a *Headquarters Neural Core*, and responds with **animated character GIFs & real movie voice lines** — with an instant live **`T` key toggle** to switch between **Inside Out Characters Mode** and **Cat Memes Fun Mode**!

### Key Highlights
* **Custom 4-Block Deep CNN** trained from scratch on **FER-2013** (28,709 training images, 7,178 test images) on Google Colab T4 GPU.
* **Zero Overfitting:** Achieved **61.1% test accuracy** vs **61.7% training accuracy** (only 0.6% generalization gap), closely approaching human-level accuracy on FER-2013 (~65%).
* **333× CPU Speedup via TFLite (XNNPACK):** Converted the trained Keras model to a multi-output TensorFlow Lite graph (`emotion_cnn_viz.tflite`), reducing inference latency from **3,409 ms** down to **10.2 ms** per frame.
* **Live Neural Core Visualization:** Extracts real-time hidden-layer activations (`Conv1 → Conv2 → Conv3 → Dense`) and loads the actual trained `Dense → Output` weights (`viz_weights.npz`) to illuminate pathways and output class neurons live.
* **Glasses-Friendly Hybrid Intelligence:** Combines **CLAHE** contrast equalization for lens glare with **MediaPipe FaceLandmarker (52 facial muscle Blendshapes)** to sharpen subtle emotions (`Sadness`, `Disgust`, `Fear`, `Anger`) even behind glasses frames.
* **Dual Live Theme Switcher (`T` Key):** Preloads both **Inside Out Mode** (default — movie character GIFs & original movie audio quotes) and **Cat Memes Mode** (fun mode — animated cat GIFs & meme audio) for instant `0 ms` live switching during demos.
* **Modern *Inside Out* UI:** 16:9 responsive & fullscreen-ready (`F` key) dark dashboard featuring wide webcam view (`550×440`), glowing color-coded face boxes (up to 2 faces), *Headquarters Neural Core*, animated character/cat GIFs + audio, and 7 glassy **Memory Orb** circular confidence gauges.

---

## 2. Emotion Mapping (*Inside Out* & *Cat Memes* Themes)

Each of the 7 standard FER-2013 classes is mapped to an *Inside Out* character identity, signature color, and dual animated GIF + MP3 packs (press **`T`** anytime to switch live):

| Class ID | FER-2013 Label | *Inside Out* Name | Signature Color | Inside Out Mode (`assets/inside_out/`) | Cat Memes Mode (`assets/cats/`) |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 0 | `angry` | **Anger** | Fiery Red (`#FF4444`) | Anger flame scream GIF + movie scream | Angry red cat GIF + yelling audio |
| 1 | `disgust` | **Disgust** | Emerald Green (`#52E06C`) | Disgust grimace GIF + *"Ugh!"* | Gagging cat GIF + disgust audio |
| 2 | `fear` | **Fear** | Nervous Violet (`#B266FF`) | Fear panicking GIF + *"No! No! Aah!"* | Creepy B&W cat GIF + horror chime |
| 3 | `happy` | **Joy** | Radiant Gold (`#FFD93D`) | Joy cheering GIF + *"Whoo-hoo!"* | Happy jumping cat GIF + *Happy* song |
| 4 | `neutral` | **Calm** | Starlight Lavender (`#C7D2FE`) | Ennui couch GIF + *"It was fine, I guess."* | Deadpan cat GIF + crickets audio |
| 5 | `sad` | **Sadness** | Cobalt Blue (`#4A90FF`) | Sadness bawling GIF + *"I only make everything worse!"* | Crying cat GIF + sad *Meow* cover |
| 6 | `surprise` | **Surprise** | Electric Orange (`#FF8C42`) | Group shocked GIF + group gasp/exclaim | Loading cat GIF + *"WOOOW!"* audio |

---

## 3. Dataset: FER-2013

The model was trained on the **Facial Expression Recognition 2013 (FER-2013)** benchmark dataset (`msambare/fer2013` on Kaggle):
* **Resolution & Format:** `48 × 48` grayscale facial crops.
* **Split:** `28,709` training images and `7,178` validation/test images across 7 emotion classes.
* **Class Imbalance Handling:** Because `disgust` has significantly fewer samples (`436` training images) than `happy` (`7,215` training images), balanced inverse-frequency **class weights** were computed automatically during training:
  $$w_c = \frac{N_{\text{total}}}{K \cdot N_c}$$
  where $K = 7$ is the number of classes and $N_c$ is the sample count for class $c$.

---

## 4. Convolutional Neural Network (CNN) Architecture

The custom CNN (`EmotionCNN` in `train_model.py` / `train_on_colab.ipynb`) consists of **4 convolutional feature-extraction blocks** followed by a **Global Average Pooling + Dense classification head**:

| Stage | Layers | Output Shape | Purpose |
| :--- | :--- | :--- | :--- |
| **Input & Norm** | `Input(48, 48, 1)` → `Rescaling(1/255)` | `(48, 48, 1)` | Normalize pixel intensities to `[0, 1]` |
| **Augmentation** | `RandomFlip("horizontal")`, `RandomRotation(0.08)`, `RandomZoom(0.10)`, `RandomTranslation(0.06)` | `(48, 48, 1)` | Prevent overfitting (active only during training) |
| **Conv Block 1** | `2 × [Conv2D(64, 3×3) + BatchNorm + ReLU]` → `MaxPool(2×2)` → `Dropout(0.25)` | `(24, 24, 64)` | Detect low-level edges, corners, and facial contours |
| **Conv Block 2** | `2 × [Conv2D(128, 3×3) + BatchNorm + ReLU]` → `MaxPool(2×2)` → `Dropout(0.25)` | `(12, 12, 128)` | Detect local parts (eyes, eyebrows, mouth corners) |
| **Conv Block 3** | `2 × [Conv2D(256, 3×3) + BatchNorm + ReLU]` → `MaxPool(2×2)` → `Dropout(0.30)` | `(6, 6, 256)` | Capture mid-level facial expression patterns |
| **Conv Block 4** | `Conv2D(512, 3×3) + BatchNorm + ReLU` → `MaxPool(2×2)` → `Dropout(0.35)` | `(3, 3, 512)` | Extract high-level semantic emotion features |
| **Classifier Head** | `GlobalAveragePooling2D` → `Dense(256) + BatchNorm + ReLU + Dropout(0.50)` → `Dense(7, softmax)` | `(7,)` | Output probability distribution over the 7 emotions |

### Training Hyperparameters (Google Colab T4 GPU)
* **Optimizer:** Adam (`initial_lr = 1e-3`)
* **Loss Function:** Sparse Categorical Cross-Entropy with balanced `class_weight`
* **Batch Size:** `64` | **Epochs:** `50` (best checkpoint saved at **Epoch 49**)
* **Callbacks:** `ModelCheckpoint` (monitor `val_accuracy`), `ReduceLROnPlateau` (`factor=0.5`, `patience=4`, `min_lr=1e-6`), `EarlyStopping` (`patience=10`)

---

## 5. Training Results & Evaluation

### Learning Curves
![Training and Validation Accuracy/Loss Curves](results/training_curves.png)

* **Best Validation Accuracy (Epoch 49):** `61.09%` (`val_loss = 1.0372`)
* **Training Accuracy (Epoch 49):** `61.71%` (`train_loss = 0.9492`)
* **Generalization Gap:** `0.62%` — confirms strong regularization with virtually zero overfitting.

### Per-Class Classification Report (FER-2013 Test Set — 7,178 Images)

| Emotion | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Anger** (`angry`) | 0.509 | 0.550 | 0.529 | 958 |
| **Disgust** (`disgust`) | 0.398 | 0.595 | 0.477 | 111 |
| **Fear** (`fear`) | 0.438 | 0.346 | 0.386 | 1,024 |
| **Joy** (`happy`) | 0.885 | 0.803 | 0.842 | 1,774 |
| **Calm** (`neutral`) | 0.545 | 0.616 | 0.578 | 1,233 |
| **Sadness** (`sad`) | 0.508 | 0.484 | 0.495 | 1,247 |
| **Surprise** (`surprise`) | 0.667 | 0.783 | 0.721 | 831 |
| **Overall Accuracy** | — | — | **0.611** | **7,178** |
| **Macro Avg** | 0.564 | 0.597 | 0.575 | 7,178 |
| **Weighted Avg** | 0.614 | 0.611 | 0.610 | 7,178 |

### Normalized Confusion Matrix
![Normalized Confusion Matrix](results/confusion_matrix.png)

---

## 6. System Architecture & Engineering Optimizations

```text
Live Webcam (640x480)
        │
        ▼
MediaPipe FaceLandmarker (up to 2 faces, 478 landmarks + 52 Blendshapes)
        │
        ├──▶ Grayscale Face ROI ──▶ CLAHE (anti-glare for glasses) ──▶ 48×48 Resize
        │                                                                   │
        │                                                                   ▼
        │                                           TFLite Multi-Output CNN (10.2 ms XNNPACK)
        │                                              ├──▶ 7-Class Emotion Probabilities
        │                                              └──▶ Live Conv1, Conv2, Conv3, Dense Activations
        │
        ├──▶ Adaptive Fusion (CNN Probs + 52 Facial Muscle Blendshapes)
        │           └──▶ Temporal Smoothing + Stability Filter + Sound Cooldown
        │
        ▼
Inside Out Modern UI (1280×720, 16:9 Responsive / Fullscreen)
  ├── Left:   Wide Webcam (550×440) + Glowing Color-Coded Face Boxes (up to 2 people)
  ├── Center: Headquarters Neural Core (Real Activations × Trained Weights)
  ├── Right:  Animated Inside Out / Cat Meme GIF + Audio (Press 'T' to Switch Live)
  └── Bottom: 7 Glassy Memory Orb Circular Progress Gauges
```

### Key Engineering Improvements
1. **333× Inference Acceleration (`TFLite XNNPACK`):**
   * Standard TensorFlow CPU eager/graph inference took ~3,409 ms per frame due to embedded augmentation layers and CPU graph overhead.
   * Stripping inference-time no-op augmentation layers and compiling into `models/emotion_cnn_viz.tflite` reduced inference to **10.2 ms/frame** while maintaining numerical equivalence (`max diff = 4.7 × 10⁻⁷`).
2. **Asynchronous Background Worker (`AsyncEmotionWorker`):**
   * Face detection and CNN inference execute in a dedicated daemon thread so the OpenCV GUI, GIF animation, and Neural Core pulses remain fluid and lag-free.
3. **Glasses-Friendly Preprocessing & Blendshapes Fusion:**
   * Applies **CLAHE** (`clipLimit=2.0`, `tileGridSize=4×4`) to equalize specular glare on glasses lenses and frame shadows.
   * Adaptively fuses CNN probabilities with **MediaPipe's 52 Facial Muscle Blendshapes**, emphasizing unobstructed lower-face muscles (`mouthFrown`, `mouthShrugLower`, `noseSneer`, `mouthUpperUp`, `mouthStretch`) to sharply separate `Sadness`, `Disgust`, `Fear`, and `Anger`.
4. **Multi-Face Priority (Up to 2 People):**
   * Independently detects, classifies, and draws a color-coded glowing bounding box + emotion pill for up to 2 faces simultaneously.
   * Automatically selects the person with the **strongest non-neutral emotion** (or largest face if both are calm) to drive the active character/meme, sound effect, Neural Core, and Memory Orbs.
5. **Instant Dual-Theme Switcher (`0 ms` via `T` Key):**
   * Preloads both `Inside Out` and `Cat Memes` GIF + MP3 packs at startup so pressing **`T`** switches themes instantaneously during a live presentation.

### User Interface Preview
![Inside Out Emotion Headquarters UI](results/ui_screenshot.png)

---

## 7. Project Directory Structure

```text
InsideOut-project/
├── app.py                      # Main real-time application (webcam, multi-face, TFLite, dual-theme audio)
├── ui_renderer.py              # Inside Out dashboard, Headquarters Neural Core, Memory Orbs, face boxes
├── config.py                   # Emotion definitions, Inside Out palette, theme packs, smoothing settings
├── train_model.py              # Local TensorFlow/Keras CNN training script
├── train_on_colab.ipynb        # Google Colab T4 GPU training notebook (Custom 4-Block CNN)
├── run.bat                     # One-click Windows launcher (uses .venv + camera 1)
├── requirements.txt            # Python dependencies
├── README.md                   # Complete project documentation
├── models/
│   ├── emotion_cnn.keras       # Trained Keras CNN checkpoint (Epoch 49)
│   ├── emotion_cnn_viz.tflite  # Multi-output TFLite model (probs + real Conv/Dense activations)
│   ├── viz_weights.npz         # Extracted real trained Dense->Output weights (8×7)
│   └── face_landmarker.task    # MediaPipe FaceLandmarker + 52 Blendshapes model
├── assets/
│   ├── inside_out/             # Default theme: 7 Inside Out character GIFs + 7 movie voice MP3s
│   │   ├── memes/
│   │   └── sounds/
│   └── cats/                   # Fun mode ('T' key): 7 animated Cat Meme GIFs + 7 meme MP3s
│       ├── memes/
│       └── sounds/
└── results/
    ├── training_curves.png     # Accuracy & Loss curves
    ├── confusion_matrix.png    # Normalized 7×7 confusion matrix
    └── ui_screenshot.png       # Live application UI preview
```

---

## 8. Installation & Usage

### Prerequisites
* **Python 3.10** (pre-configured in `.venv/`)
* Webcam (built-in laptop webcam or smartphone via **Iriun Webcam**)

### Setup (Fresh Environment)
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### Running the Application
* **One-Click Launch:** Double-click `run.bat` (or run `.\run.bat` in PowerShell).
* **Select Specific Camera:** `.\.venv\Scripts\python.exe app.py --camera 0` (or `1` for Iriun Webcam).
* **Single Image Mode:** `.\.venv\Scripts\python.exe app.py --image path\to\photo.jpg`
* **Demo Mode (Manual Preview with Keys `1`–`7`):** `.\.venv\Scripts\python.exe app.py --demo`

### Keyboard Shortcuts
| Key | Action |
| :---: | :--- |
| **`T`** | Switch live between **Inside Out Mode** and **Cat Memes Mode** |
| **`F`** | Toggle borderless **Fullscreen** mode |
| **`L`** | Show / Hide dynamic glowing face boxes |
| **`M`** | Mute / Unmute sound effects |
| **`Q` / `ESC`** | Quit the application |

---

## 9. Future Work & Potential Extensions
* **Higher-Resolution Transfer Learning:** Fine-tune `MobileNetV2` or `EfficientNetB0` at `96×96` RGB to push FER-2013 accuracy toward **68%–71%** (`app.py` already auto-detects `96×96×3` TFLite inputs with zero code changes).
* **Emotion Timeline Analytics:** Record a session's emotional arc over time and export a "Memory Core Summary" chart at the end of a session.
* **Custom User Calibration:** Allow users to capture 3-second personalized calibration clips for their own neutral/sad/angry baselines.
