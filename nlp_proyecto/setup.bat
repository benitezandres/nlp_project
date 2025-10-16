@echo off

rem Create and activate a new conda environment
conda create --name llama_hw python=3.11 -y
conda activate llama_hw

rem Install packages using conda first, then pip.
rem The channel flags (-c) are part of the conda command.
conda install pytorch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 pytorch-cuda=11.8 -c pytorch -c nvidia -y

rem Install the remaining packages using pip
pip install tqdm==4.66.1
pip install requests==2.31.0
pip install importlib-metadata==3.7.0
pip install filelock==3.0.12
pip install scikit-learn==1.2.2
pip install numpy==1.26.3
pip install tokenizers==0.13.3
pip install sentencepiece==0.1.99

echo.
echo All packages have been installed.
echo To activate your environment, open an Anaconda Prompt and run:
echo conda activate llama_hw
