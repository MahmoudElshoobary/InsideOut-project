# Inside Out — Emotion Headquarters (CNN) 🎬🔮🐱

مشروع **Artificial Neural Network (CNN)** مستوحى من فيلم **Inside Out** للتعرف على تعبيرات الوجه من الكاميرا لايف (لحد شخصين)، بيعرض **لوحة التحكم (Headquarters Neural Core)** بالأوزان الحقيقية المتدربة، و **Memory Orbs** دائرية لكل شعور (`Joy`, `Sadness`, `Anger`, `Fear`, `Disgust`, `Surprise`, `Calm`)، وبيشغّل **ميم القطة المتحرك وصوته** لكل شعور!

## هيكل المشروع
```text
Ann/
├── config.py             # إعدادات الموديل والمشاعر والـ smoothing
├── train_model.py        # كود تدريب شبكة الـ CNN على بيانات FER-2013
├── app.py                # تطبيق الكاميرا لايف + عرض ميمز القطط وتشغيل الأصوات
├── requirements.txt      # المكتبات المطلوبة
├── assets/
│   ├── memes/            # حط هنا صور أو GIFs ميمز القطط
│   └── sounds/           # حط هنا أصوات القطط (mp3 / wav)
├── data/fer2013/         # فك ضغط بيانات FER-2013 هنا (train/ و test/)
├── models/               # بيتحفظ هنا الموديل المدرب emotion_cnn.keras
└── results/              # رسومات الدقة و Confusion Matrix للتقرير
```

---

## 1. تجهيز صور وأصوات ميمز القطط
حط الصور (`.jpg`, `.png`, `.webp`, أو `.gif` متحرك) في `assets/memes/`، والأصوات (`.mp3`, `.wav`, `.ogg`) في `assets/sounds/` بنفس أسماء المشاعر:

| المشاعر (Emotion) | اسم ملف الصورة | اسم ملف الصوت |
| :--- | :--- | :--- |
| سعيد | `happy.jpg` (أو `.gif`) | `happy.mp3` |
| حزين | `sad.jpg` | `sad.mp3` |
| غاضب | `angry.jpg` | `angry.mp3` |
| متفاجئ | `surprise.jpg` | `surprise.mp3` |
| محايد | `neutral.jpg` | `neutral.mp3` |
| خائف *(اختياري)* | `fear.jpg` | `fear.mp3` |
| مشمئز *(اختياري)* | `disgust.jpg` | `disgust.mp3` |

*(لو محطتش `fear` أو `disgust`، البرنامج تلقائياً هيستخدم `surprise` و `angry` بدالهم).*

---

## 2. تثبيت المكتبات
```powershell
pip install -r requirements.txt
```

---

## 3. تجربة الميمز والأصوات فوراً (قبل التدريب)
تقدر تجرب صورك وأصواتك بالكاميرا عن طريق أزرار `1` لحد `7`:
```powershell
python app.py --demo
```

---

## 4. تدريب موديل الـ CNN
1. حمّل بيانات **FER-2013** من Kaggle (`msambare/fer2013`).
2. فك الضغط داخل `data/fer2013/` بحيث يكون جواها فولدر `train/` وفولدر `test/`.
3. شغّل التدريب:
```powershell
python train_model.py
```
*(لو جهازك مفيهوش كارت شاشة قوي، تقدر ترفع `train_model.py` و `config.py` على **Google Colab** وتفعل GPU مجاني، وبعد التدريب تنزّل ملف `emotion_cnn.keras` وتحطه في فولدر `models/` هنا).*

---

## 5. تشغيل المشروع لايف بالكاميرا
```powershell
python app.py
```
أو لتجربة صورة واحدة بدل الكاميرا:
```powershell
python app.py --image path/to/face.jpg
```

### اختصارات لوحة المفاتيح أثناء التشغيل:
* **`Q` أو `ESC`**: إغلاق البرنامج
* **`M`**: كتم / تشغيل الصوت (Mute)
* **`D`**: إظهار/إخفاء مربع الوش ونسب ثقة الـ CNN (مفيد لو الدكتور عايز يشوف أرقام الموديل)
