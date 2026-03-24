@echo off
setlocal

cd /d "%~dp0"

if not exist ".venv" (
    echo [INFO] Membuat virtual environment...
    py -3.11 -m venv .venv 2>nul
    if errorlevel 1 (
        py -3 -m venv .venv 2>nul
    )
    if errorlevel 1 (
        python -m venv .venv
    )
)

echo [INFO] Mengaktifkan virtual environment...
call ".venv\Scripts\activate.bat"

echo [INFO] Meng-upgrade pip...
python -m pip install --upgrade pip

echo [INFO] Meng-install dependencies...
pip install -r requirements-local.txt

echo [INFO] Menjalankan aplikasi...
python run.py

endlocal
