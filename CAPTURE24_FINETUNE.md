# Fine-tuning harnet on Capture-24 and predicting NHANES (10 s and 30 s windows)

Two window lengths are supported, each with its own pretrained weights:
`WINDOW=10` -> `harnet10` (`model_check_point/mtl_best.mdl`), `WINDOW=30` -> `harnet30`
(`model_check_point/mtl_30_best.mdl`, as in OxWearables/ssl-ukb). Two label schemes:
`Walmsley2020` (4 classes: sleep, sedentary, light, moderate-vigorous) and `Willetts2018` (6 classes;
exact names are printed in `data/capture24_30hz/w*/summary.txt`).

All commands are run from the repo root with `mkdir -p eofiles` done once.

1. Download: `sbatch --partition=standard --account=koffman_lab data_parsing/download_capture24.sh`
   -> `data/capture24/` (`P001.csv.gz ...`, `annotation-label-dictionary.csv`)
2. Preprocess (both windows in one pass, 100 -> 30 Hz anti-aliased):
   `sbatch slurm/c24_preprocess.sh` -> `data/capture24_30hz/w10/` and `.../w30/` (check `summary.txt` in each)
3. Smoke test (a few minutes), then subject-wise 5-fold CV for each WINDOW x LABEL combination you want:
   `sbatch --array=0 --export=ALL,LABEL=Walmsley2020,WINDOW=30,MODE=cv,EXTRA="--epochs 2 --max_windows 20000" slurm/c24_finetune.sh`
   `sbatch --array=0-4 --export=ALL,LABEL=Walmsley2020,WINDOW=30,MODE=cv slurm/c24_finetune.sh`
   `python slurm/c24_collect_cv.py runs/Walmsley2020_w30_cv_fold*`
   CV reports window-level and minute-level accuracy, each without and with HMM smoothing.
4. Final model (all subjects; a few held out for early stopping and for fitting the HMM):
   `sbatch --array=0 --export=ALL,LABEL=Walmsley2020,WINDOW=30,MODE=final slurm/c24_finetune.sh`
   -> `runs/Walmsley2020_w30_final_fold0/{best.pt,hmm.npz,label_mapping.json,model_meta.json}`
5. NHANES minute-level predictions, one run per cycle folder (see header of `slurm/nhanes_predict.sh`);
   output: one `<SEQN>.csv.gz` per participant with `pred` (argmax of mean window probabilities),
   `pred_hmm` (HMM-smoothed), class probabilities, `enmo_mg`, and QC columns (`n_raw` = raw samples in the minute,
   4800 if complete; `flat_frac` = fraction of repeated samples).

Input contract: (B,3,30*W) float32 in g, W-second windows at 30 Hz made with `resample_to_30hz()` in
`data_parsing/make_capture24_30hz.py` (NHANES: src_hz=80), windows aligned to W-second clock boundaries.
