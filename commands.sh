## steps to create conda environment and install requirements (old) 
conda create -n ssl_env python=3.7
conda activate ssl_env
pip install -r req.txt

# on UVA cluster 
module load gcc/14.2.0 python/3.13.11
python -m venv ~/envs/ssl_wearables
source ~/envs/ssl_wearables/bin/activate

# to download capture 24 
sbatch --partition=standard --account=koffman_lab data_parsing/download_capture24.sh
# to pre process the capture 24 data 
sbatch slurm/c24_preprocess.sh

# to run cross validation 
# each CV fold starts w pretrained UKB weights (mtl_best, mtl_30_best). Loads the feature extractor tensors 
# trains whole network on catpure 24 
# test 
WINDOW=30 LABEL=Walmsley2020 MODE=cv EXTRA="--epochs 2 --max_windows 20000"   sbatch --partition=gpu --account=koffman_lab --array=0 slurm/c24_finetune.sh
# cross validation w walmsley and willet labels 
WINDOW=30 LABEL=Walmsley2020 MODE=cv sbatch --partition=gpu --account=koffman_lab --array=0-4 slurm/c24_finetune.sh
WINDOW=10 LABEL=Walmsley2020 MODE=cv sbatch --partition=gpu --account=koffman_lab --array=0-4 slurm/c24_finetune.sh
WINDOW=30 LABEL=Willetts2018 MODE=cv sbatch --partition=gpu --account=koffman_lab --array=0-4 slurm/c24_finetune.sh
WINDOW=10 LABEL=Willetts2018 MODE=cv sbatch --partition=gpu --account=koffman_lab --array=0-4 slurm/c24_finetune.sh

# collect CV results 
python slurm/c24_collect_cv.py
