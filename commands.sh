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

# now run the final models on all data (no validation)
for L in Walmsley2020 Willetts2018; do for W in 10 30; do
  WINDOW=$W LABEL=$L MODE=final sbatch --partition=gpu --account=koffman_lab --array=0 slurm/c24_finetune.sh
done; done

# test on NHANES (one model)

LIMIT=3 WINDOW=30 MODEL_DIR=runs/Walmsley2020_w30_final_fold0 RAW_ROOT=../nhanes_80hz/data/csv/pax_g OUT_DIR=nhanes_test sbatch --partition=gpu --account=koffman_lab --mail-type=FAIL,END --mail-user=koffman@virginia.edu slurm/nhanes_predict.sh

# # run on nhanes
# sbatch --array=0-199 --export=ALL,RAW_ROOT=../nhanes_80hz/data/csv/pax_g,MODEL_DIR=runs/Walmsley2020_w30_final_fold0,WINDOW=30,OUT_DIR=data/nhanes_pred/walmsley_w30/pax_g,N_TASKS=200 slurm/nhanes_predict.sh
# sbatch --array=0-199 --export=ALL,RAW_ROOT=../nhanes_80hz/data/csv/pax_h,MODEL_DIR=runs/Walmsley2020_w30_final_fold0,WINDOW=30,OUT_DIR=data/nhanes_pred/walmsley_w30/pax_h,N_TASKS=200 slurm/nhanes_predict.sh

# sbatch --array=0-199 --export=ALL,RAW_ROOT=../nhanes_80hz/data/csv/pax_g,MODEL_DIR=runs/Willetts2018_w30_final_fold0,WINDOW=30,OUT_DIR=data/nhanes_pred/willetts_w30/pax_g,N_TASKS=200 slurm/nhanes_predict.sh
# sbatch --array=0-199 --export=ALL,RAW_ROOT=../nhanes_80hz/data/csv/pax_h,MODEL_DIR=runs/Willetts2018_w30_final_fold0,WINDOW=30,OUT_DIR=data/nhanes_pred/willetts_w30/pax_h,N_TASKS=200 slurm/nhanes_predict.sh

# test on NHANES (two models)
sbatch --array=0 --export=ALL,RAW_ROOT=../nhanes_80hz/data/csv/pax_g,MODEL_DIR="runs/Walmsley2020_w30_final_fold0 runs/Willetts2018_w30_final_fold0",WINDOW=30,OUT_DIR="nhanes_test_w nhanes_test_wi",N_TASKS=1,LIMIT=3 slurm/nhanes_predict.sh

# run on NHANES 
for C in g h; do
sbatch --array=0-199 --export=ALL,RAW_ROOT=../nhanes_80hz/data/csv/pax_$C,MODEL_DIR="runs/Walmsley2020_w30_final_fold0 runs/Willetts2018_w30_final_fold0",WINDOW=30,OUT_DIR="data/nhanes_pred/walmsley_w30/pax_$C data/nhanes_pred/willetts_w30/pax_$C",N_TASKS=200 slurm/nhanes_predict.sh
done

## find the ones that failed 
ls data/nhanes_pred/walmsley_w30/*/*failed*
ls data/nhanes_pred/willetts_w30/*/*failed*

Rnosave R/01_nhanes_join.R -J NH_JOIN --array=1-199 --mem=15G -o eofiles/%x_%A_%a.out -e eofiles/%x_%A_%a.err --partition=standard
Rnosave R/01b_nhanes_actinet_join.R -J NH_AJ --array=1-199 --mem=15G -o eofiles/%x_%A_%a.out -e eofiles/%x_%A_%a.err --partition=standard

Rnosave R/02_make_1440.R -J MAKE_1440 --mem=100G --nodes=1 --ntasks=1 --cpus-per-task=8 -o eofiles/%x_%A.out -e eofiles/%x_%A.err --partition=standard
Rnosave R/02b_make_1440_actinet.R -J MAKEA_1440 --mem=100G --nodes=1 --ntasks=1 --cpus-per-task=8 -o eofiles/%x_%A.out -e eofiles/%x_%A.err --partition=standard
Rnosave R/02c_get_confusion.R -J MAKE_CONF --mem=120G --nodes=1 --ntasks=1 --cpus-per-task=8 -o eofiles/%x_%A.out -e eofiles/%x_%A.err --partition=standard
Rnosave R/02c_get_confusion_walms.R -J MAKE_CONFW --mem=120G --nodes=1 --ntasks=1 --cpus-per-task=8 -o eofiles/%x_%A.out -e eofiles/%x_%A.err --partition=standard
Rnosave R/02c_get_confusion_v2.R -J MAKE_CONFV2 --mem=120G --nodes=1 --ntasks=1 --cpus-per-task=8 -o eofiles/%x_%A.out -e eofiles/%x_%A.err --partition=standard

Rnosave R/02_get_daily_summaries.R -J MAKE_SUMM --mem=150G --nodes=1 --ntasks=1 --cpus-per-task=8 -o eofiles/%x_%A.out -e eofiles/%x_%A.err --partition=standard
Rnosave R/02b_get_daily_summaries_actinet.R -J MAKE_SUMM_ACTI --mem=150G --nodes=1 --ntasks=1 --cpus-per-task=8 -o eofiles/%x_%A.out -e eofiles/%x_%A.err --partition=standard


Rnosave R/get_disagree_actinet.R -J DISAGREE --mem=150G --nodes=1 --ntasks=1 --cpus-per-task=8 -o eofiles/%x_%A.out -e eofiles/%x_%A.err --partition=standard


