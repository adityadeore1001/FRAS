import os
import sqlite3
from datetime import datetime, date

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    session,
    send_file,
)
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

import numpy as np
import cv2
try:
  import face_recognition
  HAS_FACE_RECOG = True
except Exception:
  face_recognition = None
  HAS_FACE_RECOG = False
import io
import csv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
DB_PATH = os.path.join(BASE_DIR, "database.db")

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = "replace-with-a-secure-random-secret-key"


def get_db_connection():
  """Create a new SQLite connection with row access by name."""
  conn = sqlite3.connect(DB_PATH)
  conn.row_factory = sqlite3.Row
  return conn


def init_db():
  """Initialize database tables if they do not exist."""
  conn = get_db_connection()
  cur = conn.cursor()

  cur.execute(
      """
      CREATE TABLE IF NOT EXISTS students (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          student_id TEXT UNIQUE NOT NULL,
          name TEXT NOT NULL,
          email TEXT UNIQUE NOT NULL,
          password TEXT NOT NULL,
          image_path TEXT
      )
      """
  )

  cur.execute(
      """
      CREATE TABLE IF NOT EXISTS attendance (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          student_id TEXT NOT NULL,
          name TEXT NOT NULL,
          date TEXT NOT NULL,
          time TEXT NOT NULL
      )
      """
  )

  conn.commit()
  conn.close()


def login_required(view_func):
  """Decorator to protect routes for authenticated students."""

  def wrapper(*args, **kwargs):
    if "student_id" not in session:
      flash("Please log in to access this page.", "warning")
      return redirect(url_for("login"))
    return view_func(*args, **kwargs)

  wrapper.__name__ = view_func.__name__
  return wrapper


def admin_required(view_func):
  """Decorator to protect routes for admin users."""

  def wrapper(*args, **kwargs):
    if not session.get("admin_logged_in"):
      flash("Admin access required.", "danger")
      return redirect(url_for("login"))
    return view_func(*args, **kwargs)

  wrapper.__name__ = view_func.__name__
  return wrapper


def encode_and_save_face(image_path: str, student_id: str) -> bool:
  """
  Load an image, compute a face encoding and save it to the models folder.
  Returns True on success, False if no face was found.
  """
  if not HAS_FACE_RECOG:
    return False

  image = face_recognition.load_image_file(image_path)
  encodings = face_recognition.face_encodings(image)
  if not encodings:
    return False

  encoding = encodings[0]
  encoding_path = os.path.join(MODELS_DIR, f"{student_id}.npy")
  np.save(encoding_path, encoding)
  return True


def load_known_faces():
  """
  Load all known face encodings from disk and match them with student records.
  Returns (encodings, student_ids, names).
  """
  conn = get_db_connection()
  cur = conn.cursor()
  cur.execute("SELECT student_id, name FROM students")
  rows = cur.fetchall()
  conn.close()

  if not HAS_FACE_RECOG:
    return [], [], []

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
  """Insert attendance record if not already present for today."""
  today_str = date.today().isoformat()
  now_str = datetime.now().strftime("%H:%M:%S")

  conn = get_db_connection()
  cur = conn.cursor()
  cur.execute(
      """
      SELECT id FROM attendance
      WHERE student_id = ? AND date = ?
      """,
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


def run_recognition_session():
  """
  Start a blocking webcam recognition session.
  This opens a camera window on the server machine until 'q' is pressed.
  """
  if not HAS_FACE_RECOG:
    flash(
        "Face recognition library not installed. Install `face_recognition` and its native dependencies to enable this feature.",
        "warning",
    )
    return

  known_encodings, student_ids, names = load_known_faces()
  if not known_encodings:
    flash("No trained faces found. Please register at least one student.", "warning")
    return

  video_capture = cv2.VideoCapture(0)
  if not video_capture.isOpened():
    flash("Unable to access webcam.", "danger")
    return

  try:
    while True:
      ret, frame = video_capture.read()
      if not ret:
        break

      # Resize frame for speed
      small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
      rgb_small = small_frame[:, :, ::-1]

      face_locations = face_recognition.face_locations(rgb_small)
      face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

      for (top, right, bottom, left), face_encoding in zip(
          face_locations, face_encodings
      ):
        # Compute distances and best match
        distances = face_recognition.face_distance(known_encodings, face_encoding)
        if len(distances) == 0:
          continue

        best_index = int(np.argmin(distances))
        best_distance = distances[best_index]

        # Lower distance means better match
        threshold = 0.6
        if best_distance <= threshold:
          matched_id = student_ids[best_index]
          matched_name = names[best_index]
          confidence = max(0.0, (1.0 - best_distance) * 100.0)

          # Scale back face locations to original frame size
          top *= 4
          right *= 4
          bottom *= 4
          left *= 4

          # Draw rectangle and label
          cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
          label = f"{matched_name} ({confidence:.1f}%)"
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

          # Mark attendance if not already marked today
          mark_attendance(matched_id, matched_name)
        else:
          # Unknown face visualization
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
          "Press 'q' to stop FRAS recognition",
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
    video_capture.release()
    cv2.destroyAllWindows()


@app.route("/")
def index():
  return render_template("index.html")


@app.route("/register", methods=["GET", "POST"])
def register():
  if request.method == "POST":
    name = request.form.get("name", "").strip()
    student_id = request.form.get("student_id", "").strip()
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")
    image = request.files.get("face_image")

    if not all([name, student_id, email, password, image]):
      flash("All fields including face image are required.", "warning")
      return redirect(url_for("register"))

    # Basic validation
    if len(password) < 8:
      flash("Password must be at least 8 characters long.", "warning")
      return redirect(url_for("register"))

    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT id FROM students WHERE student_id = ? OR email = ?",
        (student_id, email),
    )
    exists = cur.fetchone()
    if exists:
      conn.close()
      flash("Student ID or email already registered.", "danger")
      return redirect(url_for("register"))

    # Save face image
    filename = secure_filename(f"{student_id}_{image.filename}")
    image_path = os.path.join(DATASET_DIR, filename)
    image.save(image_path)

    # Encode and store face
    try:
      encoded_ok = encode_and_save_face(image_path, student_id)
    except Exception:
      encoded_ok = False

    if not encoded_ok:
      # Remove saved file if encoding fails
      if os.path.exists(image_path):
        os.remove(image_path)
      conn.close()
      flash(
          "No clear face detected in the uploaded image. "
          "Please upload a front-facing image with good lighting.",
          "danger",
      )
      return redirect(url_for("register"))

    hashed_password = generate_password_hash(password)
    cur.execute(
        """
        INSERT INTO students (student_id, name, email, password, image_path)
        VALUES (?, ?, ?, ?, ?)
        """,
        (student_id, name, email, hashed_password, image_path),
    )
    conn.commit()
    conn.close()

    flash("Registration successful. You can now log in to FRAS.", "success")
    return redirect(url_for("login"))

  return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
  # Hardcoded admin credentials
  ADMIN_ID = "admin"
  ADMIN_PASSWORD = "admin123"

  if request.method == "POST":
    student_id = request.form.get("student_id", "").strip()
    password = request.form.get("password", "")

    # Admin login branch
    if student_id == ADMIN_ID and password == ADMIN_PASSWORD:
      session.clear()
      session["admin_logged_in"] = True
      flash("Admin logged in successfully.", "success")
      return redirect(url_for("admin_dashboard"))

    # Student login branch
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT * FROM students WHERE student_id = ?",
        (student_id,),
    )
    row = cur.fetchone()
    conn.close()

    if row and check_password_hash(row["password"], password):
      session.clear()
      session["student_id"] = row["student_id"]
      session["student_name"] = row["name"]
      flash("Logged in to FRAS successfully.", "success")
      return redirect(url_for("dashboard"))

    flash("Invalid credentials. Please try again.", "danger")
    return redirect(url_for("login"))

  return render_template("login.html")


@app.route("/dashboard")
@login_required
def dashboard():
  student_id = session.get("student_id")
  student_name = session.get("student_name")

  conn = get_db_connection()
  cur = conn.cursor()
  cur.execute(
      """
      SELECT date, time
      FROM attendance
      WHERE student_id = ?
      ORDER BY date DESC, time DESC
      """,
      (student_id,),
  )
  records = cur.fetchall()
  conn.close()

  return render_template(
      "dashboard.html",
      student_name=student_name,
      student_id=student_id,
      records=records,
  )


@app.route("/admin")
@admin_required
def admin_dashboard():
  today_str = date.today().isoformat()

  conn = get_db_connection()
  cur = conn.cursor()
  cur.execute(
      """
      SELECT student_id, name, date, time
      FROM attendance
      WHERE date = ?
      ORDER BY time DESC
      """,
      (today_str,),
  )
  today_attendance = cur.fetchall()
  conn.close()

  return render_template("admin.html", today_attendance=today_attendance)


@app.route("/start_recognition")
@admin_required
def start_recognition():
  """
  Start the FRAS recognition session.
  This will open a webcam window on the server machine running the app.
  """
  run_recognition_session()
  flash("Face recognition session ended.", "info")
  return redirect(url_for("admin_dashboard"))


@app.route("/export_csv")
@admin_required
def export_csv():
  """Export full attendance table as a CSV download."""
  conn = get_db_connection()
  cur = conn.cursor()
  cur.execute(
      """
      SELECT student_id, name, date, time
      FROM attendance
      ORDER BY date DESC, time DESC
      """
  )
  rows = cur.fetchall()
  conn.close()

  output = io.StringIO()
  writer = csv.writer(output)
  writer.writerow(["Student ID", "Name", "Date", "Time"])
  for row in rows:
    writer.writerow([row["student_id"], row["name"], row["date"], row["time"]])

  mem = io.BytesIO()
  mem.write(output.getvalue().encode("utf-8"))
  mem.seek(0)
  filename = f"fras_attendance_{date.today().isoformat()}.csv"
  return send_file(
      mem,
      mimetype="text/csv",
      as_attachment=True,
      download_name=filename,
  )


@app.route("/logout")
def logout():
  session.clear()
  flash("You have been logged out of FRAS.", "info")
  return redirect(url_for("index"))


if __name__ == "__main__":
  init_db()
  app.run(debug=True)

