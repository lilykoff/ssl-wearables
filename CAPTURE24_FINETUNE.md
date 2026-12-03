# Fine-tuning harnet10 on Capture-24 (both label schemes)

1. `bash data_parsing/download_capture24.sh` (or `sbatch` it) -> `data/capture24/` with `P001.csv.gz ...` and `annotation-label-dictionary.csv`.
   All scripts default to paths inside the repo (`data/`, `runs/`, both git-ignored) when submitted from the repo root; override with env vars RAW_DIR / OUT_DIR / DATA_DIR / RUNS.
2. `mkdir -p eofiles`; edit partition/conda lines in the slurm scripts; `sbatch slurm/c24_preprocess.sh`
   -> `data/capture24_30hz_w10/` with X.npy (N,300,3) @30 Hz, Y_Walmsley2020.npy, Y_Willetts2018.npy, ...
3. Subject-wise 5-fold CV (accuracy estimate), one array job per label scheme:
   `sbatch --array=0-4 --export=ALL,LABEL=Walmsley2020,MODE=cv slurm/c24_finetune.sh`
   `sbatch --array=0-4 --export=ALL,LABEL=Willetts2018,MODE=cv slurm/c24_finetune.sh`
   `python slurm/c24_collect_cv.py runs/Walmsley2020_cv_fold*`
4. Final model per label scheme (all subjects, val subjects only for early stopping):
   `sbatch --array=0 --export=ALL,LABEL=Walmsley2020,MODE=final slurm/c24_finetune.sh`
   -> `runs/<LABEL>_final_fold0/{best.pt,label_mapping.json,model_meta.json}` = what NHANES inference will load.

Do a quick test first by adding `EXTRA="--epochs 2 --max_windows 20000"` to `--export` (quoted).
Input contract for inference: (B,3,300) float32, g units, 10 s @ 30 Hz made with
`resample_to_30hz()` in `data_parsing/make_capture24_30hz.py` (NHANES: src_hz=80).
