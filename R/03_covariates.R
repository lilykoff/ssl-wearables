### 

library(tidyverse) 

# download covars from github
if (!file.exists(here::here("data", "covariates_accel_mortality_df.rds"))) {
  url = "https://github.com/lilykoff/nhanes_steps_mortality/raw/refs/heads/main/data/covariates_accel_mortality_df.rds"
  download.file(url, here::here("data", "covariates_accel_mortality_df.rds"))
}

if (!file.exists(here::here("data", "nhanes_PAXPREDM.csv.xz"))) {
  url = "https://physionet.org/files/minute-level-step-count-nhanes/1.0.3/csv/nhanes_1440_PAXPREDM.csv.xz?download"
  download.file(url, here::here("data", "nhanes_PAXPREDM.csv.xz"))
}

if (!file.exists(here::here("data", "nhanes_PAXMTSM.csv.xz"))) {
  url = "https://physionet.org/files/minute-level-step-count-nhanes/1.0.3/csv/nhanes_1440_PAXMTSM.csv.xz?download"
  download.file(url, here::here("data", "nhanes_PAXMTSM.csv.xz"))
}


if (!file.exists(here::here("data", "nhanes_steps.csv.xz"))) {
  url = "https://physionet.org/files/minute-level-step-count-nhanes/1.0.3/csv/nhanes_1440_scsslsteps.csv.xz?download"
  download.file(url, here::here("data", "nhanes_steps.csv.xz"))
}

if (!file.exists(here::here("data", "nhanes_flags.csv.xz"))) {
  url = "https://physionet.org/files/minute-level-step-count-nhanes/1.0.3/csv/nhanes_1440_PAXFLGSM.csv.xz?download"
  download.file(url, here::here("data", "nhanes_flags.csv.xz"))
}

covars = read_rds(here::here("data", "covariates_accel_mortality_df.rds")) 

covars = covars |> 
  mutate(age_cat = cut(age_in_years_at_screening, breaks = c(0, 18, 30, 40, 50, 60, 70, 80, Inf), include.lowest = TRUE, right = FALSE))
summary(covars$age_cat)
summaries = read_csv(here::here("results","nhanes_daily_summaries.csv.gz"),
                     col_types = cols(SEQN = col_character()))

valid = summaries |> 
  filter(nhanes_wear >= 1368) |> 
  mutate(across(.cols = everything(), ~if_else(is.nan(.x), NA, .x)))

valid_summarized = 
  valid |> 
  group_by(SEQN) |> 
  summarize(across(-PAXDAYM, ~mean(.x, na.rm = TRUE)),
            n_valid_days = n(),
            .groups = "drop") |> 
  mutate(across(.cols = everything(), ~if_else(is.nan(.x), NA, .x)))
                   

joined = valid |> full_join(covars, by = "SEQN") |> 
  dplyr::select(-contains("peak"))
joined_summ = valid_summarized |> full_join(covars, by = "SEQN") |> 
  dplyr::select(-contains("peak"))

write_rds(joined, here::here("results", "daily_df_joined.rds"))
write_rds(joined_summ, here::here("results", "subj_df_joined.rds"))

