#!/usr/bin/env bash
# run.sh — launch ChurnShield AI dashboard
set -e
echo "🛡️  ChurnShield AI — Customer Churn Prediction System"
echo "======================================================="
echo "Installing dependencies…"
pip install -r requirements.txt -q
echo "Starting Streamlit dashboard…"
streamlit run app.py --server.port 8501 --server.headless false
