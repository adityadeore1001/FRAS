"""
Utility script for FRAS – Face Recognition Attendance System.

This script scans the dataset/ directory, generates face encodings for all
student images and saves them into the models/ directory. It is optional
because the main app encodes faces at registration time, but useful if you
ever change the encoding approach or need to regenerate models.
"""

import os
import sqlite3

import numpy as np
import face_recognition

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
DB_PATH = os.path.join(BASE_DIR, "database.db")

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


def get_db_connection():
  conn = sqlite3.connect(DB_PATH)
  conn.row_factory = sqlite3.Row
  return conn


def train_all():
  conn = get_db_connection()
  cur = conn.cursor()
  cur.execute("SELECT student_id, image_path FROM students")
  rows = cur.fetchall()
  conn.close()

  total = 0
  success = 0

  for row in rows:
    total += 1
    sid = row["student_id"]
    image_path = row["image_path"]
    if not image_path or not os.path.exists(image_path):
      print(f"[WARN] Missing image for {sid}, skipping.")
      continue

    try:
      image = face_recognition.load_image_file(image_path)
      encodings = face_recognition.face_encodings(image)
      if not encodings:
        print(f"[WARN] No face found for {sid}, skipping.")
        continue
      encoding = encodings[0]
      out_path = os.path.join(MODELS_DIR, f"{sid}.npy")
      np.save(out_path, encoding)
      success += 1
      print(f"[OK] Encoded face for {sid}")
    except Exception as exc:
      print(f"[ERROR] Failed to encode {sid}: {exc}")

  print(f"Finished. Encoded {success}/{total} students.")


if __name__ == "__main__":
  train_all()

