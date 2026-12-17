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
           wake_wear >= 420)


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
  summarize(n_valid_days = n(), 
            across(starts_with("min"), ~ mean(.x, na.rm = TRUE)), .groups = "drop")

steps_persub =
  steps_final %>%
  group_by(SEQN) %>%
  summarize(n_valid_days = n(), 
            across(starts_with("min"), ~ mean(.x, na.rm = TRUE)), .groups = "drop")


pa_df_persub =
  mims_persub %>% mutate(SEQN = as.character(SEQN)) %>%
  left_join(covars, by = "SEQN") %>%
  rename(psu = masked_variance_pseudo_psu, strata = masked_variance_pseudo_stratum) %>%
  mutate(cat_race =
           case_when(race_hispanic_origin == "Non-Hispanic White" ~ "NH White",
                     race_hispanic_origin == "Non-Hispanic Black" ~ "NH Black",
                     race_hispanic_origin %in% c("Other Hispanic", "Mexican American") ~ "Hispanic",
                     .default = "Other"),
         cat_race = factor(cat_race, levels = c("NH White", "NH Black", "Hispanic", "Other"))) |> 
  dplyr::select(
    SEQN,
    data_release_cycle,
    psu,
    strata,
    gender,
    age_in_years_at_screening,
    full_sample_2_year_interview_weight,
    full_sample_2_year_mec_exam_weight,
    # race_hispanic_origin,
    cat_bmi,
    cat_race,
    n_valid_days,
    starts_with("min_")
  )
  


steps_df_persub =
  steps_persub %>% mutate(SEQN = as.character(SEQN)) %>%
  left_join(covars, by = "SEQN") %>%
  rename(psu = masked_variance_pseudo_psu, strata = masked_variance_pseudo_stratum) %>%
  mutate(cat_race =
           case_when(race_hispanic_origin == "Non-Hispanic White" ~ "NH White",
                     race_hispanic_origin == "Non-Hispanic Black" ~ "NH Black",
                     race_hispanic_origin %in% c("Other Hispanic", "Mexican American") ~ "Hispanic",
                     .default = "Other"),
         cat_race = factor(cat_race, levels = c("NH White", "NH Black", "Hispanic", "Other"))) |> 
  dplyr::select(
    SEQN,
    data_release_cycle,
    psu,
    strata,
    gender,
    age_in_years_at_screening,
    full_sample_2_year_interview_weight,
    full_sample_2_year_mec_exam_weight,
    # race_hispanic_origin,
    cat_bmi,
    cat_race,
    n_valid_days,
    starts_with("min_")
  )

write_rds(pa_df_persub,
          here::here("data", "mims_1440_valid_persub.rds"))
write_rds(steps_df_persub,
          here::here("data", "steps_1440_valid_persub.rds"))



### walmsley -- same 
### outcome: mean PA profile
### predictors: age, sex, BMI, race/ethnicity



walmsley = read_csv(here::here("results", "nhanes_1440_walmsley.csv.gz"))
# make sure walmsley and wear in same order

walmsley = walmsley |> right_join(wear |> dplyr::select(SEQN, PAXDAYM))
walmsley_mat = walmsley |> dplyr::select(starts_with("min")) |> as.matrix()

# replace w/ NA if nonwear 
walmsley_mat[!wear_mat_lgl] <- NA_real_


walmsley = walmsley |> dplyr::select(-starts_with("min")) |> 
  bind_cols(walmsley_mat)

walmsley_small =
  walmsley %>%
  right_join(include_days, by = c("SEQN", "PAXDAYM"))

sleep = 
  walmsley_small |> 
  mutate(across(starts_with("min"), ~(.x == "sleep") * 1))
sed = 
  walmsley_small |> 
  mutate(across(starts_with("min"), ~(.x == "sedentary") * 1))

light = 
  walmsley_small |> 
  mutate(across(starts_with("min"), ~(.x == "light") * 1))

mvpa = walmsley_small |> 
  mutate(across(starts_with("min"), ~(.x == "moderate-vigorous") * 1))

sed_hour = 
  sed |> 
  pivot_longer(cols = starts_with("min")) |> 
  mutate(min = as.numeric(sub(".*min\\_", "", name)),
         hour = floor((min-1)/ 60) + 1) |> 
  group_by(hour, PAXDAYM, SEQN) |> 
  summarize(value = sum(value, na.rm = TRUE), .groups = "drop") |> 
  group_by(SEQN, hour) |> 
  summarize(value = mean(value, na.rm = TRUE), .groups = "drop") |> 
  pivot_wider(names_from = hour, values_from = value, names_prefix = "hour_")

light_hour = 
  light |> 
  pivot_longer(cols = starts_with("min")) |> 
  mutate(min = as.numeric(sub(".*min\\_", "", name)),
         hour = floor((min-1)/ 60) + 1) |> 
  group_by(hour, PAXDAYM, SEQN) |> 
  summarize(value = sum(value, na.rm = TRUE), .groups = "drop") |> 
  group_by(SEQN, hour) |> 
  summarize(value = mean(value, na.rm = TRUE), .groups = "drop") |> 
  pivot_wider(names_from = hour, values_from = value, names_prefix = "hour_")


mvpa_hour = 
  mvpa |> 
  pivot_longer(cols = starts_with("min")) |> 
  mutate(min = as.numeric(sub(".*min\\_", "", name)),
         hour = floor((min-1)/ 60) + 1) |> 
  group_by(hour, PAXDAYM, SEQN) |> 
  summarize(value = sum(value, na.rm = TRUE), .groups = "drop") |> 
  group_by(SEQN, hour) |> 
  summarize(value = mean(value, na.rm = TRUE), .groups = "drop") |> 
  pivot_wider(names_from = hour, values_from = value, names_prefix = "hour_")



sed_persub =
  sed_hour %>% mutate(SEQN = as.character(SEQN)) %>%
  left_join(covars, by = "SEQN") %>%
  rename(psu = masked_variance_pseudo_psu, strata = masked_variance_pseudo_stratum) %>%
  mutate(cat_race =
           case_when(race_hispanic_origin == "Non-Hispanic White" ~ "NH White",
                     race_hispanic_origin == "Non-Hispanic Black" ~ "NH Black",
                     race_hispanic_origin %in% c("Other Hispanic", "Mexican American") ~ "Hispanic",
                     .default = "Other"),
         cat_race = factor(cat_race, levels = c("NH White", "NH Black", "Hispanic", "Other"))) |> 
  dplyr::select(
    SEQN,
    data_release_cycle,
    psu,
    strata,
    gender,
    age_in_years_at_screening,
    full_sample_2_year_interview_weight,
    full_sample_2_year_mec_exam_weight,
    # race_hispanic_origin,
    cat_bmi,
    cat_race,
    starts_with("hour_")
  )



light_persub =
  light_hour %>% mutate(SEQN = as.character(SEQN)) %>%
  left_join(covars, by = "SEQN") %>%
  rename(psu = masked_variance_pseudo_psu, strata = masked_variance_pseudo_stratum) %>%
  mutate(cat_race =
           case_when(race_hispanic_origin == "Non-Hispanic White" ~ "NH White",
                     race_hispanic_origin == "Non-Hispanic Black" ~ "NH Black",
                     race_hispanic_origin %in% c("Other Hispanic", "Mexican American") ~ "Hispanic",
                     .default = "Other"),
         cat_race = factor(cat_race, levels = c("NH White", "NH Black", "Hispanic", "Other"))) |> 
  dplyr::select(
    SEQN,
    data_release_cycle,
    psu,
    strata,
    gender,
    age_in_years_at_screening,
    full_sample_2_year_interview_weight,
    full_sample_2_year_mec_exam_weight,
    # race_hispanic_origin,
    cat_bmi,
    cat_race,
    starts_with("hour_")
  )


mvpa_persub =
  mvpa_hour %>% mutate(SEQN = as.character(SEQN)) %>%
  left_join(covars, by = "SEQN") %>%
  rename(psu = masked_variance_pseudo_psu, strata = masked_variance_pseudo_stratum) %>%
  mutate(cat_race =
           case_when(race_hispanic_origin == "Non-Hispanic White" ~ "NH White",
                     race_hispanic_origin == "Non-Hispanic Black" ~ "NH Black",
                     race_hispanic_origin %in% c("Other Hispanic", "Mexican American") ~ "Hispanic",
                     .default = "Other"),
         cat_race = factor(cat_race, levels = c("NH White", "NH Black", "Hispanic", "Other"))) |> 
  dplyr::select(
    SEQN,
    data_release_cycle,
    psu,
    strata,
    gender,
    age_in_years_at_screening,
    full_sample_2_year_interview_weight,
    full_sample_2_year_mec_exam_weight,
    # race_hispanic_origin,
    cat_bmi,
    cat_race,
    starts_with("hour_")
  )


write_rds(sed_persub, here::here("data", "sed_hour_valid_persub.rds"))
write_rds(light_persub, here::here("data", "light_hour_valid_persub.rds"))
write_rds(mvpa_persub, here::here("data", "mvpa_hour_valid_persub.rds"))

