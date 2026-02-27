#!/usr/bin/env bash -l
set -euo pipefail

conda create -y --name QEMBiasMit python=3.9 pip
conda activate QEMBiasMit
pip install -r requirements.txt