#!/usr/bin/env bash
set -e
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 &
sleep 2
python -m streamlit run app/streamlit_app.py --server.port ${PORT:-8501} --server.address 0.0.0.0 --server.headless true
