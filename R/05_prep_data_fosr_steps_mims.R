### outcome: mean PA profile
### predictors: age, sex, BMI, race/ethnicity
find_mode <- function(x) {
  x = x[!is.na(x)]
  u <- unique(x)
  tab <- tabulate(match(x, u))
  u[tab == max(tab)]
}

library(tidyverse)

## prep data
covars = read_rds(here::here("data", "covariates_accel_mortality_df.rds")) |> 
  select(SEQN, data_release_cycle, gender, age_in_years_at_screening, race_hispanic_origin,
       full_sample_2_year_mec_exam_weight, cat_bmi,
       contains("stratum"), contains("psu"), standing_height_cm)

valid_days = read_rds(here::here("results", "valid_day_key.rds"))
df_include = read_rds(here::here("results", "subj_df_include.rds")) |> 
  select(SEQN, data_release_cycle, gender, cat_age, cat_race, cat_age_coarse, cat_bmi_coarse, cat_bmi, wt_4yr,
         wt_4yr_norm, contains("psu"), contains("stratum"))

steps = read_csv(here::here("data", "nhanes_steps.csv.xz"),
                 col_types = cols(SEQN = col_character()))
wear = read_csv(here::here("data", "nhanes_PAXPREDM.csv.xz"),
                col_types = cols(SEQN = col_character()))
flags = read_csv(here::here("data", "nhanes_flags.csv.xz"),
                 col_types = cols(SEQN = col_character()))
mims = read_csv(here::here("data", "nhanes_PAXMTSM.csv.xz"),
                col_types = cols(SEQN = col_character()))

all.equal(wear %>% dplyr::select(SEQN, PAXDAYM),
          flags %>% dplyr::select(SEQN, PAXDAYM))
all.equal(mims %>% dplyr::select(SEQN, PAXDAYM),
          flags %>% dplyr::select(SEQN, PAXDAYM))
all.equal(steps %>% dplyr::select(SEQN, PAXDAYM),
          flags %>% dplyr::select(SEQN, PAXDAYM))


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

# use rowsums to quickly get total number of minute per day with wear
wear_summary_vec = rowSums(wear_mat_lgl, na.rm = TRUE)
# use rowsums to get total number of minutes with nonzero MIMS
mims_summary_vec = rowSums(mims_mat_lgl, na.rm = TRUE)
# same for wake
wake_summary_vec = rowSums(wake_mat_lgl, na.rm = TRUE)

# get wear summary


include_days =
  valid_days |> 
  filter(SEQN %in% df_include$SEQN)

steps_small =
  steps %>%
  right_join(include_days, by = c("SEQN", "PAXDAYM"))

mims_small =
  mims %>%
  right_join(include_days, by = c("SEQN", "PAXDAYM"))

wear_small =
  wear %>%
  right_join(include_days, by = c("SEQN", "PAXDAYM"))

flags_small =
  flags %>%
  right_join(include_days, by = c("SEQN", "PAXDAYM"))

# get rid of steps minutes that are nonwear OR flagged
wear_mat = wear_small %>% dplyr::select(starts_with("min")) %>% as.matrix()
flag_mat = flags_small %>% dplyr::select(starts_with("min")) %>% as.matrix()
mims_mat = mims_small %>% dplyr::select(starts_with("min")) %>% as.matrix()
steps_mat = steps_small %>% dplyr::select(starts_with("min")) %>% as.matrix()

wear_mat_lgl = matrix(wear_mat == 3,
                      nrow = nrow(wear_mat),
                      ncol = ncol(wear_mat))
## replace entires in wear mat with NA if flag is TRUE
steps_mat_filt = ifelse(wear_mat_lgl, NA, steps_mat)
## replace entries in mims mat with NA if flag is TRUE
steps_mat_filt2 = ifelse(flag_mat, NA, steps_mat_filt)

mims_mat_filt = ifelse(wear_mat_lgl, NA, mims_mat)
mims_mat_filt2 = ifelse(flag_mat, NA, mims_mat_filt)

steps_final =
  steps_small %>%
  dplyr::select(-starts_with("min")) %>%
  bind_cols(steps_mat_filt2)

mims_final =
  mims_small %>%
  dplyr::select(-starts_with("min")) %>%
  bind_cols(mims_mat_filt2)


mims_persub =
  mims_final %>%
  group_by(SEQN) %>%
  summarize(n_valid_days = n(), 
            across(starts_with("min"), ~ mean(.x, na.rm = TRUE)), .groups = "drop")

steps_persub =
  steps_final %>%
  group_by(SEQN) %>%
  summarize(n_valid_days = n(), 
            across(starts_with("min"), ~ mean(.x, na.rm = TRUE)), .groups = "drop")


pa_df_persub =
  mims_persub %>% mutate(SEQN = as.character(SEQN)) %>%
  left_join(df_include, by = "SEQN") %>%
  rename(psu = masked_variance_pseudo_psu, strata = masked_variance_pseudo_stratum) 
  


steps_df_persub =
  steps_persub %>% mutate(SEQN = as.character(SEQN)) %>%
  left_join(df_include, by = "SEQN") %>%
  rename(psu = masked_variance_pseudo_psu, strata = masked_variance_pseudo_stratum) 


write_rds(pa_df_persub, here::here("data", "mims_1440_valid_persub.rds"))
write_rds(steps_df_persub, here::here("data", "steps_1440_valid_persub.rds"))





### activity counts (AC) and log10(AC + 1): same exclusions as steps / MIMS
### (non-wear and flagged minutes -> NA), same valid days, per-subject mean profile
ac = read_csv(here::here("data", "nhanes_AC.csv.xz"),
              col_types = cols(SEQN = col_character()))

ac_small =
  ac %>%
  right_join(include_days, by = c("SEQN", "PAXDAYM"))

# rows must line up with wear / flags (all were right-joined to include_days)
stopifnot(identical(ac_small |> dplyr::select(SEQN, PAXDAYM),
                    wear_small |> dplyr::select(SEQN, PAXDAYM)),
          identical(ac_small |> dplyr::select(SEQN, PAXDAYM),
                    flags_small |> dplyr::select(SEQN, PAXDAYM)))

ac_mat = ac_small %>% dplyr::select(starts_with("min")) %>% as.matrix()
ac_mat[(wear_mat == 3) %in% TRUE | flag_mat %in% TRUE] <- NA_real_
log_ac_mat = log10(ac_mat + 1)

make_persub = function(mat) {
  ac_small %>%
    dplyr::select(-starts_with("min")) %>%
    bind_cols(as_tibble(mat)) %>%
    group_by(SEQN) %>%
    summarize(n_valid_days = n(),
              across(starts_with("min"), ~ mean(.x, na.rm = TRUE)), .groups = "drop") %>%
    mutate(SEQN = as.character(SEQN)) %>%
    left_join(df_include, by = "SEQN") %>%
    rename(psu = masked_variance_pseudo_psu, strata = masked_variance_pseudo_stratum)
}

ac_df_persub = make_persub(ac_mat)
log_ac_df_persub = make_persub(log_ac_mat)

write_rds(ac_df_persub, here::here("data", "ac_1440_valid_persub.rds"))
write_rds(log_ac_df_persub, here::here("data", "log_ac_1440_valid_persub.rds"))
