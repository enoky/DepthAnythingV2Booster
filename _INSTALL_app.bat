@echo off
echo ================================================
echo DepthAnythingV2Booster - Blackwell GPU Edition (CUDA 12.8+)
echo ================================================

call python -m venv venv
call venv\Scripts\activate.bat

echo.
echo [1/9] Upgrading pip...
python -m pip install --upgrade pip

echo.
echo [2/9] Pinning setuptools...
python -m pip install "setuptools>=70.0.0,<81" --force-reinstall

echo.
echo [3/9] Installing PyTorch + torchvision for Blackwell...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

echo.
echo [4/9] Installing remaining packages...
pip install transformers peft pillow numpy matplotlib opencv-python timm

echo.
echo [5/9] Installing openmim + helpers...
pip install -U openmim tabulate

echo.
echo [6/9] Removing openxlab conflict...
pip uninstall openxlab -y

echo.
echo [7/9] Re-pinning setuptools...
python -m pip install "setuptools>=70.0.0,<81" --force-reinstall

echo.
echo [8/9] Installing MMCV-lite...
mim install mmcv-lite

echo.
echo [9/9] Fixing yapf/mmengine missing dependency...
pip install platformdirs

echo.
echo ================================================
echo Installation finished successfully!
echo ================================================
echo.
echo Test it now:
call python -c "import torch, mmcv; print('Torch version:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('MMCV version:', mmcv.__version__)"
pause