# VitalLens

**More Clarity at :** https://siddhubn.github.io/VitalLens/

A webcam-based computer-vision prototype that estimates heart rate and blood pressure from a short face video. A user can sign in locally, capture video, view experimental estimates, and download the latest result as a PDF.

## Run locally

Use Python 3.10 (the repository specifies 3.10.12) and a browser with webcam access. From the repository root:

```sh
python -m venv .venv
source .venv/bin/activate
cd backend
python -m pip install -r requirements.txt
python app.py
```

Open [http://127.0.0.1:5000/](http://127.0.0.1:5000/), create a demo account, and start a capture. Run from `backend/` so Flask can find the bundled model and create its local SQLite database. Flask also serves the frontend templates and static files, so no separate frontend build is required.

OpenCV finds the face and samples color changes from the forehead. NumPy and SciPy extract signal features, a bundled scikit-learn model produces estimates, and the server generates the PDF. Dependencies are not pinned, so model loading can depend on library versions.

This is an experiment, not a clinically validated device. Use test accounts and consenting participants; do not deploy the Flask debug server publicly.
