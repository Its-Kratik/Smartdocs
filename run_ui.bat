@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe -m streamlit run ui/app.py --server.port 8501
