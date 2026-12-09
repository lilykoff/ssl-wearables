### outcome: mean PA profile
### predictors: age, sex, BMI, race/ethnicity


library(tidyverse)

## prep data
covars = read_rds(here::here("data", "covariates_accel_mortality_df.rds"))


steps = read_csv(here::here("data", "nhanes_steps.csv.xz"))
wear = read_csv(here::here("data", "nhanes_PAXPREDM.csv.xz"))
flags = read_csv(here::here("data", "nhanes_flags.csv.xz"))
mims = read_csv(here::here("data", "nhanes_PAXMTSM.csv.xz"))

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
wear_summary =
  wear %>%
  dplyr::select(SEQN, PAXDAYM) %>%
  bind_cols(non_flag_wear = wear_summary_vec) %>%
  bind_cols(non_zero_MIMS = mims_summary_vec) %>%
  bind_cols(wake_wear = wake_summary_vec) %>%
  mutate(include = non_flag_wear >= 1368 &
           wake_wear >= 420 & non_zero_MIMS >= 420)


include_days =
  wear_summary %>%
  group_by(SEQN) %>%
  mutate(days_per_sub = sum(include)) %>%
  ungroup() %>%
  mutate(include_final = days_per_sub >= 3 & include) %>%
  filter(include_final) %>%
  dplyr::select(SEQN, PAXDAYM)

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
  summarize(across(starts_with("min"), ~ mean(.x, na.rm = TRUE)), .groups = "drop")

steps_persub =
  steps_final %>%
  group_by(SEQN) %>%
  summarize(across(starts_with("min"), ~ mean(.x, na.rm = TRUE)), .groups = "drop")


pa_df_persub =
  mims_persub %>% mutate(SEQN = as.character(SEQN)) %>%
  left_join(covars, by = "SEQN") %>%
  rename(psu = masked_variance_pseudo_psu, strata = masked_variance_pseudo_stratum) %>%
  dplyr::select(
    SEQN,
    data_release_cycle,
    psu,
    strata,
    gender,
    age_in_years_at_screening,
    full_sample_2_year_interview_weight,
    full_sample_2_year_mec_exam_weight,
    race_hispanic_origin,
    cat_bmi,
    starts_with("min_")
  )


steps_df_persub =
  steps_persub %>% mutate(SEQN = as.character(SEQN)) %>%
  left_join(covars, by = "SEQN") %>%
  rename(psu = masked_variance_pseudo_psu, strata = masked_variance_pseudo_stratum) %>%
  dplyr::select(
    SEQN,
    data_release_cycle,
    psu,
    strata,
    gender,
    age_in_years_at_screening,
    full_sample_2_year_interview_weight,
    full_sample_2_year_mec_exam_weight,
    race_hispanic_origin,
    cat_bmi,
    starts_with("min_")
  )

write_rds(pa_df_persub,
          here::here("data", "mims_1440_valid_persub.rds"))
write_rds(steps_df_persub,
          here::here("data", "steps_1440_valid_persub.rds"))
