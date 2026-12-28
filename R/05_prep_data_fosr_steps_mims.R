### outcome: mean PA profile
### predictors: age, sex, BMI, race/ethnicity

library(tidyverse)

force = FALSE
# per-subject mean minute-level profiles (1440 columns), one file per outcome
out_files = c(mims = here::here("data", "mims_1440_valid_persub.rds"),
              steps = here::here("data", "steps_1440_valid_persub.rds"),
              ac = here::here("data", "ac_1440_valid_persub.rds"))

covars = read_rds(here::here("data", "covariates_accel_mortality_df.rds")) |> 
  select(SEQN, data_release_cycle, gender, age_in_years_at_screening, race_hispanic_origin, cat_bmi,
         contains("stratum"), contains("psu"), standing_height_cm)

valid_days = read_rds(here::here("results", "valid_day_key.rds"))
df_include = read_rds(here::here("results", "subj_df_include.rds")) |> 
  select(SEQN, data_release_cycle, gender, cat_age, cat_race, cat_age_coarse, cat_bmi_coarse, cat_bmi, wt_4yr,
         wt_4yr_norm, contains("psu"), contains("stratum"))

if(!all(file.exists(out_files)) || force) {
  steps = read_csv(here::here("data", "nhanes_steps.csv.xz"),
                   col_types = cols(SEQN = col_character()))
  wear = read_csv(here::here("data", "nhanes_PAXPREDM.csv.xz"),
                  col_types = cols(SEQN = col_character()))
  flags = read_csv(here::here("data", "nhanes_flags.csv.xz"),
                   col_types = cols(SEQN = col_character()))
  mims = read_csv(here::here("data", "nhanes_PAXMTSM.csv.xz"),
                  col_types = cols(SEQN = col_character()))
  ac = read_csv(here::here("data", "nhanes_AC.csv.xz"),
                col_types = cols(SEQN = col_character()))
  
  # all.equal(wear %>% dplyr::select(SEQN, PAXDAYM),
  #           flags %>% dplyr::select(SEQN, PAXDAYM))
  # all.equal(mims %>% dplyr::select(SEQN, PAXDAYM),
  #           flags %>% dplyr::select(SEQN, PAXDAYM))
  # all.equal(steps %>% dplyr::select(SEQN, PAXDAYM),
  #           flags %>% dplyr::select(SEQN, PAXDAYM))
  
  
  mims_mat = mims %>% dplyr::select(starts_with("min")) %>% as.matrix()
  wear_mat = wear %>% dplyr::select(starts_with("min")) %>% as.matrix()
  flag_mat = flags %>% dplyr::select(starts_with("min")) %>% as.matrix()
  ## replace entires in wear mat with NA if flag is TRUE
  wear_mat_filt = ifelse(flag_mat, NA, wear_mat)
  ## replace entries in mims mat with NA if flag is TRUE
  mims_mat_filt = ifelse(flag_mat, NA, mims_mat)
  
  # create logical matrix where wear is 1, 2, or 4
  wear_mat_lgl = matrix(
    wear_mat_filt %in% c(1, 2, 4),
    nrow = nrow(wear_mat_filt),
    ncol = ncol(wear_mat_filt)
  )
  # create logical matrix where true if MIMS > 0
  mims_mat_lgl = matrix(mims_mat_filt > 0,
                        nrow = nrow(mims_mat_filt),
                        ncol = ncol(mims_mat_filt))
  
  wake_mat_lgl = matrix(wear_mat_filt == 1,
                        nrow = nrow(wear_mat_filt),
                        ncol = ncol(wear_mat_filt))

  
  # get wear summary
  
  include_days =
    valid_days |> 
    filter(SEQN %in% df_include$SEQN)
  
  # keep only valid days of included participants (same rows / order for every source)
  small = list(steps = steps, mims = mims, ac = ac, wear = wear, flags = flags) |> 
    map(~ right_join(.x, include_days, by = c("SEQN", "PAXDAYM")))
  
  # rows must line up across sources
  keys = small$wear |> dplyr::select(SEQN, PAXDAYM)
  stopifnot(all(map_lgl(small, ~ identical(.x |> dplyr::select(SEQN, PAXDAYM), keys))))
  
  mat_of = function(d) d %>% dplyr::select(starts_with("min")) %>% as.matrix()
  wear_mat = mat_of(small$wear)
  flag_mat = mat_of(small$flags)
  
  # get rid of minutes that are nonwear OR flagged (set to NA)
  drop_mat = (wear_mat == 3) %in% TRUE | flag_mat %in% TRUE
  dim(drop_mat) = dim(wear_mat)
  filter_mat = function(d) {
    m = mat_of(d)
    m[drop_mat] = NA_real_
    m
  }
  steps_mat_filt = filter_mat(small$steps)
  mims_mat_filt  = filter_mat(small$mims)
  ac_mat_filt    = filter_mat(small$ac)

  
  # per-subject mean profile across valid days, joined to covariates / survey design
  make_persub = function(mat) {
    colnames(mat) = colnames(mat_of(small$wear))
    small$wear %>%
      dplyr::select(-starts_with("min")) %>%
      bind_cols(as_tibble(mat)) %>%
      group_by(SEQN) %>%
      summarize(n_valid_days = n(),
                across(starts_with("min"), ~ mean(.x, na.rm = TRUE)), .groups = "drop") %>%
      mutate(SEQN = as.character(SEQN)) %>%
      left_join(df_include, by = "SEQN") %>%
      rename(psu = masked_variance_pseudo_psu, strata = masked_variance_pseudo_stratum)
  }
  
  write_rds(make_persub(mims_mat_filt),    out_files[["mims"]])
  write_rds(make_persub(steps_mat_filt),   out_files[["steps"]])
  write_rds(make_persub(ac_mat_filt),      out_files[["ac"]])
}
