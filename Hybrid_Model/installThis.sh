#!/bin/bash

# Direktori instalasi Miniconda
MINICONDA_DIR="$HOME/miniconda3"

echo "===== RecBole Environment Setup ====="

# 1. Download Miniconda jika belum ada
if [ ! -f "$HOME/Miniconda3-latest-Linux-x86_64.sh" ]; then
    echo "Downloading Miniconda..."
    wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O "$HOME/Miniconda3-latest-Linux-x86_64.sh"
fi

# 2. Install Miniconda jika belum terinstall
if [ ! -d "$MINICONDA_DIR" ]; then
    echo "Installing Miniconda..."
    bash "$HOME/Miniconda3-latest-Linux-x86_64.sh" -b -p "$MINICONDA_DIR"
fi

# 3. Load conda ke shell
eval "$($MINICONDA_DIR/bin/conda shell.bash hook)"

# 4. Update conda
echo "Updating conda..."
conda update -n base -c defaults conda -y

# 5. Buat environment baru
ENV_NAME="recbole_env"

echo "Creating environment $ENV_NAME with Python 3.10..."

conda create -n $ENV_NAME python=3.10 -y

# 6. Aktifkan environment
conda activate $ENV_NAME

# 7. Install PyTorch GPU (compatible CUDA 12)
echo "Installing PyTorch..."

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# 8. Install Jupyter
pip install notebook ipykernel

python -m ipykernel install --user --name $ENV_NAME --display-name "$ENV_NAME"

# 9. Install RecBole
echo "Installing RecBole..."
pip install recbole

echo "===== Installation Completed Successfully ====="

# NOTEE:
# pip install numpy==1.24.4
# pip install setuptools==68.2.2

# pip install --force-reinstall \
# numpy==1.24.4 \
# pandas==2.1.1 \
# scipy==1.11.1 \
# scikit-learn==1.3.0
# pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128 --force-reinstall