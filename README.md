# Smart Attendance System

A Flask-based attendance management prototype that uses face embeddings to identify enrolled students and staff, record attendance, and export records to Excel.

## Overview

The application combines a web interface with a computer-vision recognition pipeline. Face representations are generated with DeepFace and compared with enrolled embeddings using nearest-neighbor matching. MongoDB stores user, student, staff, and attendance-record data.

## Features

- Student and staff record management
- Face enrollment from uploaded or captured images
- Face representation and nearest-neighbor matching
- Attendance record management
- Login sessions with hashed passwords
- Excel export for attendance records
- Image type, size, and decoding validation

## Technology

| Component | Technology |
|---|---|
| Web application | Python, Flask |
| Face processing | DeepFace, TensorFlow, OpenCV |
| Matching | scikit-learn NearestNeighbors |
| Data processing | NumPy |
| Database | MongoDB, PyMongo |
| Spreadsheet export | OpenPyXL |

## Run locally

### Requirements

- Python compatible with the pinned dependencies
- MongoDB running locally or a reachable MongoDB instance
- A webcam for live image capture

### 1. Clone the repository

```bash
git clone https://github.com/ahmed1-khaled/Smart-Attendance-System.git
cd Smart-Attendance-System
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the application

The application uses `mongodb://localhost:27017/` by default. Set the following environment variables before starting it:

| Variable | Purpose |
|---|---|
| `MONGO_URI` | MongoDB connection string |
| `ADMIN_USERNAME` | Username for the initial administrator account |
| `ADMIN_PASSWORD` | Password for the initial administrator account |
| `SECRET_KEY` | Flask session signing key; required when `APP_ENV=production` |
| `APP_ENV` | Set to `production` to enable production cookie settings and require `SECRET_KEY` |

Example for Windows PowerShell:

```powershell
$env:MONGO_URI = "mongodb://localhost:27017/"
$env:ADMIN_USERNAME = "admin"
$env:ADMIN_PASSWORD = "replace-with-a-unique-password"
$env:SECRET_KEY = "replace-with-a-long-random-secret"
python app.py
```

Use unique credentials and a securely generated secret. The application does not create a default administrator password.

## Data model

The application uses the `attendance` MongoDB database and the following collections:

- `students` — enrolled student records and face embeddings
- `staff` — enrolled staff records and face embeddings
- `users` — application login accounts
- `records` — attendance records

## Security and privacy

Face images and embeddings are sensitive biometric data. Use this project only with informed consent and appropriate institutional authorization. Restrict database access, protect administrator credentials and the Flask secret key, and do not expose a development server directly to the public internet.

Configure `APP_ENV=production` and a strong `SECRET_KEY` before any production-style deployment. Review the data-retention and access policies required in your environment.

## Limitations

- Recognition quality depends on camera quality, lighting, enrollment images, and the matching configuration.
- The repository does not currently publish a benchmark dataset or measured accuracy, precision, recall, or latency results. No performance guarantee is claimed.
- This is an evolving project, not a certified biometric identity system.

## Repository structure

```text
Smart-Attendance-System/
├── app.py
├── requirements.txt
├── static/
├── templates/
└── README.md
```

## License

No license file is currently included in this repository. Contact the repository owner before reusing or redistributing the code.
