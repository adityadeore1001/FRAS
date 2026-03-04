"""
Standalone recognition runner for FRAS – Face Recognition Attendance System.

This script mirrors the /start_recognition workflow from app.py but can be
run directly from the terminal for testing:

  python recognize.py
"""

import os
import sqlite3
from datetime import datetime, date

import numpy as np
import cv2
import face_recognition

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DB_PATH = os.path.join(BASE_DIR, "database.db")


def get_db_connection():
  conn = sqlite3.connect(DB_PATH)
  conn.row_factory = sqlite3.Row
  return conn


def load_known_faces():
  conn = get_db_connection()
  cur = conn.cursor()
  cur.execute("SELECT student_id, name FROM students")
  rows = cur.fetchall()
  conn.close()

  encodings = []
  student_ids = []
  names = []

  for row in rows:
    sid = row["student_id"]
    encoding_path = os.path.join(MODELS_DIR, f"{sid}.npy")
    if os.path.exists(encoding_path):
      try:
        encoding = np.load(encoding_path)
        encodings.append(encoding)
        student_ids.append(sid)
        names.append(row["name"])
      except Exception:
        continue

  return encodings, student_ids, names


def mark_attendance(student_id: str, name: str):
  today_str = date.today().isoformat()
  now_str = datetime.now().strftime("%H:%M:%S")

  conn = get_db_connection()
  cur = conn.cursor()
  cur.execute(
      "SELECT id FROM attendance WHERE student_id = ? AND date = ?",
      (student_id, today_str),
  )
  existing = cur.fetchone()

  if existing:
    conn.close()
    return False

  cur.execute(
      """
      INSERT INTO attendance (student_id, name, date, time)
      VALUES (?, ?, ?, ?)
      """,
      (student_id, name, today_str, now_str),
  )
  conn.commit()
  conn.close()
  return True


def main():
  known_encodings, student_ids, names = load_known_faces()
  if not known_encodings:
    print("No known encodings found. Register students first.")
    return

  cap = cv2.VideoCapture(0)
  if not cap.isOpened():
    print("Unable to access webcam.")
    return

  try:
    while True:
      ret, frame = cap.read()
      if not ret:
        break

      small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
      rgb_small = small_frame[:, :, ::-1]

      face_locations = face_recognition.face_locations(rgb_small)
      face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

      for (top, right, bottom, left), face_encoding in zip(
          face_locations, face_encodings
      ):
        distances = face_recognition.face_distance(known_encodings, face_encoding)
        if len(distances) == 0:
          continue

        best_index = int(np.argmin(distances))
        best_distance = distances[best_index]
        threshold = 0.6

        if best_distance <= threshold:
          sid = student_ids[best_index]
          name = names[best_index]
          confidence = max(0.0, (1.0 - best_distance) * 100.0)

          top *= 4
          right *= 4
          bottom *= 4
          left *= 4

          cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
          label = f"{name} ({confidence:.1f}%)"
          cv2.rectangle(
              frame,
              (left, bottom - 25),
              (right, bottom),
              (0, 255, 0),
              cv2.FILLED,
          )
          cv2.putText(
              frame,
              label,
              (left + 4, bottom - 7),
              cv2.FONT_HERSHEY_DUPLEX,
              0.45,
              (0, 0, 0),
              1,
          )

          mark_attendance(sid, name)
        else:
          top *= 4
          right *= 4
          bottom *= 4
          left *= 4
          cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
          cv2.rectangle(
              frame,
              (left, bottom - 25),
              (right, bottom),
              (0, 0, 255),
              cv2.FILLED,
          )
          cv2.putText(
              frame,
              "Unknown",
              (left + 4, bottom - 7),
              cv2.FONT_HERSHEY_DUPLEX,
              0.45,
              (255, 255, 255),
              1,
          )

      cv2.putText(
          frame,
          "FRAS – Press 'q' to stop",
          (10, 25),
          cv2.FONT_HERSHEY_DUPLEX,
          0.6,
          (255, 255, 255),
          1,
      )
      cv2.imshow("FRAS – Face Recognition Attendance System", frame)

      if cv2.waitKey(1) & 0xFF == ord("q"):
        break
  finally:
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
  main()

