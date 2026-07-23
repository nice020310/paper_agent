# Run Locally on Windows

This guide assumes PowerShell.

## 1. Enter the project

```powershell
cd "E:\ai agent\picture\Multimedia-Forensics-Agent"
```

## 2. Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this once in the current terminal:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
```

## 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Create local env file

```powershell
Copy-Item .env.example .env
```

## 5. Start FastAPI backend

```powershell
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open:

- http://127.0.0.1:8000
- http://127.0.0.1:8000/docs
- http://127.0.0.1:8000/health

## 6. Start Streamlit frontend

Open a second PowerShell window:

```powershell
cd "E:\ai agent\picture\Multimedia-Forensics-Agent"
.\.venv\Scripts\Activate.ps1
python -m streamlit run frontend/streamlit_app.py --server.port 8501
```

Open:

- http://localhost:8501

## Acceptance Criteria for Step 1

- FastAPI starts without import errors.
- `GET /health` returns `{"status":"ok", ...}`.
- Streamlit starts and shows the project home page.
- Streamlit can connect to the FastAPI backend.

## Troubleshooting

### `uvicorn` is not recognized

Use module mode:

```powershell
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### `streamlit` is not recognized

Use module mode:

```powershell
python -m streamlit run frontend/streamlit_app.py --server.port 8501
```

### Backend connection fails in Streamlit

Check that FastAPI is running on port 8000:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

If you changed the backend port, update `BACKEND_URL` in `.env`.
