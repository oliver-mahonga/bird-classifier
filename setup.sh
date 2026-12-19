#!/usr/bin/env bash
# One-time setup: makes a virtual environment and installs the libraries.
set -e
cd "$(dirname "$0")"

if ! command -v python3 >/dev/null; then
  echo "python3 not found. Install it with: sudo apt install python3 python3-venv python3-pip"
  exit 1
fi

python3 -m venv .venv || { echo "Run: sudo apt install python3-venv  then try again"; exit 1; }
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
echo
echo "Setup finished. Next: ./run_all.sh"
#etract
#train the model
#perform the evaluation matrices
#use the model 
