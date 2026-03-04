# FRAS – Face Recognition Attendance System

FRAS (Face Recognition Attendance System) is a complete web-based attendance solution for institutes, built with:

- **Frontend**: HTML, CSS, JavaScript (no frontend frameworks)
- **Backend**: Python **Flask**
- **AI / Vision**: **OpenCV** + **face_recognition**
- **Database**: **SQLite** (`database.db`)

It is designed as a final year diploma project and includes student registration, face-based attendance, admin dashboard, CSV export, and a professional SaaS-style UI.

---

## 1. Features

- **Student**
  - Register with **Name, Student ID, Email, Password, Face Image**
  - Face image saved in `dataset/`
  - Face encoding generated with `face_recognition` and stored in `models/`
  - Login with sessions (Flask `session`)
  - Dashboard with personal attendance history
  - Logout

- **Admin**
  - Hardcoded admin login (ID: `admin`, password: `admin123`)
  - Admin panel with:
    - **Start Face Recognition** (opens webcam using OpenCV)
    - Real-time face detection and recognition
    - Automatic attendance marking in **SQLite**
    - **Duplicate prevention** (only one record per student per date)
    - Today’s attendance table
    - **Export attendance as CSV**

- **AI Workflow**
  - At registration:
    - Save uploaded image to `dataset/`
    - Generate face encoding
    - Save encoding as `models/<student_id>.npy`
  - At recognition:
    - Load encodings from `models/`
    - Open webcam and detect faces
    - Compare with known encodings
    - On match:
      - Check if attendance already exists for that student today
      - Insert new record if not yet marked

- **Security / Best Practices**
  - Passwords hashed with `werkzeug.security.generate_password_hash`
  - Flask session for login state
  - Server-side form validation and checks
  - Clean route separation for student and admin

---

## 2. Project Structure

```text
FRAS/
├── app.py                 # Main Flask application
├── train_model.py         # Utility: regenerate encodings from dataset + DB
├── recognize.py           # Standalone recognition script (optional)
├── database.db            # SQLite database (auto-created if missing)
├── requirements.txt       # Python dependencies
├── README.md              # This file
│
├── dataset/               # Uploaded student face images
├── models/                # Saved face encodings (.npy)
│
├── static/
│   ├── css/
│   │   └── style.css      # Shared styling (dark blue SaaS theme)
│   └── js/
│       └── script.js      # Basic front-end interactions
│
└── templates/
    ├── base.html          # Layout, navbar, flash messages
    ├── index.html         # Home / marketing page for FRAS
    ├── register.html      # Student registration
    ├── login.html         # Student & admin login
    ├── dashboard.html     # Student attendance dashboard
    └── admin.html         # Admin control panel
```

---

## 3. Installation & Setup

### 3.1. Prerequisites

- Python **3.9+** (recommended)
- A working **webcam** on the machine running the server
- `pip` for installing dependencies
- On Windows you may need extra libraries for `dlib`/`face_recognition` depending on your Python environment (prebuilt wheels are commonly available).

### 3.2. Create and activate a virtual environment (recommended)

```bash
cd FRAS

# Windows
python -m venv venv
venv\Scripts\activate

# Linux / macOS (if you run it there)
python3 -m venv venv
source venv/bin/activate
```

### 3.3. Install dependencies

```bash
pip install -r requirements.txt
```

This installs:

- `Flask`
- `opencv-python`
- `face_recognition`
- `numpy`
- `pandas`
- `Werkzeug`

### 3.4. Run the development server

```bash
python app.py
```

By default Flask runs at `http://127.0.0.1:5000/`.

The first run will automatically create `database.db` and the required tables.

---

## 4. Using FRAS

### 4.1. Student registration

1. Open `http://127.0.0.1:5000/`.
2. Click **Register** or go directly to `/register`.
3. Fill in:
   - Full Name
   - Student ID
   - Email
   - Password (min 8 characters)
   - Upload Face Image (front-facing, good lighting)
4. Submit the form.
5. FRAS:
   - Saves the image to `dataset/`
   - Generates a face encoding
   - Saves encoding as `models/<student_id>.npy`
   - Stores student record in `students` table

If no face is detected, FRAS shows an error and asks for a better image.

### 4.2. Student login & dashboard

1. Go to `/login`.
2. Enter **Student ID** and **Password** (created at registration).
3. On success, FRAS stores the student in session and redirects to `/dashboard`.
4. The dashboard shows:
   - Student ID
   - Basic stats (total sessions)
   - Table of attendance records (date, time, status Present)
5. Use the **Logout** button (navbar) to end the session.

### 4.3. Admin login & panel

1. Go to `/login`.
2. Use admin demo credentials:
   - **ID**: `admin`
   - **Password**: `admin123`
3. FRAS logs you in as admin and redirects to `/admin`.
4. Admin panel shows:
   - Description of FRAS control
   - Buttons:
     - **Start Face Recognition** (`/start_recognition`)
     - **Download CSV Report** (`/export_csv`)
   - Today’s attendance table.

### 4.4. Start recognition (webcam)

1. While logged in as admin, click **Start Face Recognition**.
2. FRAS will:
   - Load all encodings from `models/`
   - Open the default webcam using OpenCV
   - Detect faces and compare against known encodings
   - For each confident match:
     - Draw a green rectangle and label (`Name (confidence%)`)
     - Call `mark_attendance(...)` to store `(student_id, name, date, time)`
     - **Prevent duplicates**: only one row per student per date
3. A window titled **“FRAS – Face Recognition Attendance System”** appears.
4. Press **`q`** on the keyboard while the window is focused to stop the session.
5. FRAS returns to the admin dashboard and shows a flash message that the session ended.

> Note: The recognition window appears on the machine where Flask is running (typically the admin PC in a lab/classroom).

### 4.5. Export attendance as CSV

1. In the admin panel, click **Download CSV Report**.
2. FRAS queries the entire `attendance` table and streams a CSV file with:
   - `Student ID, Name, Date, Time`
3. Save this file and open it with Excel / LibreOffice / Google Sheets.

---

## 5. Database Schema

### 5.1. Table: `students`

- `id` – INTEGER PRIMARY KEY AUTOINCREMENT
- `student_id` – TEXT, unique ID provided by institute
- `name` – TEXT, full name
- `email` – TEXT, unique email
- `password` – TEXT, **hashed** using `werkzeug.security.generate_password_hash`
- `image_path` – TEXT, path to the saved face image in `dataset/`

### 5.2. Table: `attendance`

- `id` – INTEGER PRIMARY KEY AUTOINCREMENT
- `student_id` – TEXT, foreign key reference to `students.student_id`
- `name` – TEXT, denormalized for convenience
- `date` – TEXT (`YYYY-MM-DD`)
- `time` – TEXT (`HH:MM:SS`)

---

## 6. Extra Scripts

### 6.1. `train_model.py`

- Regenerates all face encodings from the images stored in `dataset/` and the students in `database.db`.
- Helpful if:
  - You change the encoding parameters
  - You manually modify images and want to refresh encodings

Run:

```bash
python train_model.py
```

### 6.2. `recognize.py`

- Standalone version of the recognition loop.
- Useful for testing FRAS camera logic without going through the Flask routes.

Run:

```bash
python recognize.py
```

---

## 7. Notes for Final Year Submission

- **Technology stack clearly demonstrated**:
  - Flask routing, templates, sessions, flash messages
  - OpenCV + face_recognition for AI / vision
  - SQLite for a simple but real database
  - Clean, responsive UI using only HTML, CSS, and vanilla JS
- **Security**:
  - No plain-text passwords
  - Session-based login for both student and admin
  - Basic validation on forms and file inputs
- **Extensibility ideas**:
  - Add course/subject mapping to attendance
  - Multi-admin accounts with DB storage instead of a hardcoded admin
  - Role-based permissions
  - API endpoints for mobile integration

This project is ready to run, demo, and extend as a professional-looking **FRAS – Face Recognition Attendance System** for a final year diploma project.

