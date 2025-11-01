[ai_face_attendance_project_readme.md](https://github.com/user-attachments/files/23283554/ai_face_attendance_project_readme.md)
# AI Face Recognition Attendance — Project README

## Project overview
A lightweight face-recognition attendance system built with OpenCV (LBPH), Python and pyttsx3 for voice greetings. The project supports: dataset collection, model training, real-time recognition, daily CSV attendance logging and voice greetings.

---

## Prerequisites
- Python 3.10+ (this project used 3.10 in a conda env)
- Conda (recommended)
- Packages: `opencv-contrib-python`, `numpy<2`, `pandas`, `pyttsx3`, `Pillow`

Install (recommended inside a conda env):

```bash
conda create -n ai_env python=3.10 -y
conda activate ai_env
pip install opencv-contrib-python==4.8.1.78 numpy==1.26.4 pandas pyttsx3 pillow
```

---

## Folder structure
```
ai_learning/
├── dataset/                    # Captured face images (User.ID.count.jpg)
├── attendance/                 # Generated attendance CSV files
├── AI_Smart_Login.ipynb        # Notebook used during development (optional)
├── face_data_collector.py      # Script: captures face images for a user
├── face_trainer.py             # Script: trains LBPH model, writes trainer.yml
├── face_model.yml              # (optional) trained model file
├── labels.pkl                  # mapping name->id (if used)
├── face_recognizer.py          # Basic recognition (viewer) script
├── face_recognizer_attendance.py # Final script: recognition + daily CSV + voice
├── requirements.txt            # (auto-generated list of pip packages)
└── README.md                   # This README (user-facing)
```

---

## File descriptions
- `face_data_collector.py`: Opens webcam, captures ~50 grayscale face samples per user and saves to `dataset/` with filenames `User.<id>.<count>.jpg`.
- `face_trainer.py`: Reads the `dataset/`, trains an LBPH recognizer and writes `trainer.yml` (or `face_model.yml` depending on naming).
- `face_recognizer.py`: Live recognition viewer — draws boxes + labels and shows confidence.
- `face_recognizer_attendance.py`: Production-ready script that loads the trained model and label map, logs recognized names into `attendance/attendance_YYYY-MM-DD.csv`, and uses `pyttsx3` to speak a welcome message.
- `AI_Smart_Login.ipynb`: Notebook with step-by-step experiments and helper cells (optional to keep for portfolio/demo).

---

## How to run (quick)
1. Activate your environment:
```bash
conda activate ai_env
cd C:\Users\HASAN\Desktop\ai_learning
```

2. Collect data for a new user (choose a numeric ID, e.g., `1`):
```bash
python face_data_collector.py
```

3. Train the model:
```bash
python face_trainer.py
# output: trainer.yml (or face_model.yml)
```

4. Run the attendance recognizer:
```bash
python face_recognizer_attendance.py
```

Attendance CSV files are created inside `attendance/` and named `attendance_YYYY-MM-DD.csv`.

---

## Git & GitHub (quick setup)
If you want to upload this project to GitHub, from inside `ai_learning/`:

```bash
git init
git add .
git commit -m "Initial commit: AI face attendance system"
# create a repo on GitHub and then:
git remote add origin <your-repo-url>
git push -u origin main
```

Add a `.gitignore` (recommended) containing:
```
__pycache__/
*.pyc
dataset/
attendance/
*.yml
*.pkl
.ipynb_checkpoints/
```

> Tip: Keep `dataset/`, `attendance/`, and model files out of the repo (or store models in a release asset).

---

## requirements.txt (suggested)
You can create `requirements.txt` with:
```bash
pip freeze > requirements.txt
```
But a minimal list for this project is:
```
opencv-contrib-python==4.8.1.78
numpy==1.26.4
pandas
pyttsx3
Pillow
```

---

## Next steps / Extensions (ideas for your portfolio)
- Multiple-user registration UI and automatic ID assignment
- Store attendance in SQLite/Postgres and build a Flask dashboard
- Web UI with Streamlit for live camera + logs
- Add email/Telegram notifications when unknown faces are detected
- Replace LBPH with a more robust deep-learning face embedding (FaceNet / ArcFace) and fine-tune

---

## License
Add a license file if you plan to publish. MIT is recommended for portfolios.

---

## Contact
Author: Hasan Ikbal
Project: AI Face Attendance — built for portfolio and internship demonstration


*End of README*

