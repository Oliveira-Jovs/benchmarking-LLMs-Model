#!/bin/bash
#SBATCH --job-name=job_transf
#SBATCH --ntasks=1
#SBATCH --mem 32G
#SBATCH -c 8
#SBATCH -o job_transf.log
#SBATCH --gres=gpu:1
#SBATCH --mail-type=FAIL,END,ARRAY_TASK
#SBATCH	--mail-user=jvos3@cin.ufpe.br
#SBATCH --partition=main
#SBATCH --time=24:00:00

module load Python3.10
python -m venv venv
source $HOME/venv/bin/activate
which python
pip install torch torchvision numpy matplotlib scikit-learn seaborn timm pandas

python ve-model.py
