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

covars = 
  covars |> 
  select(SEQN, data_release_cycle, gender, age_in_years_at_screening, race_hispanic_origin,
         full_sample_2_year_mec_exam_weight, cat_bmi,
         contains("stratum"), contains("psu"), standing_height_cm)

covars = covars |> 
  mutate(cat_age = cut(age_in_years_at_screening, breaks = c(0, 18, 30, 40, 50, 60, 70, 80, Inf), include.lowest = TRUE, right = FALSE))
summary(covars$cat_age)

summaries = read_csv(here::here("results","nhanes_daily_summaries_actinet.csv.gz"),
                     col_types = cols(SEQN = col_character()))


valid = summaries |> 
  filter(nhanes_wear >= 1368 & nonzero_mims >= 420 & nhanes_wake >= 420) |> 
  mutate(across(.cols = everything(), ~if_else(is.nan(.x), NA, .x)))

## save "include days df" 
valid_key = 
  valid |> 
  select(SEQN, PAXDAYM)

write_rds(valid_key, here::here("results", "valid_day_key.rds"))

valid_actinet = 
  valid |> 
  select(-contains("v2"), -contains("v3"))


valid_summarized = 
  valid_actinet |> 
  group_by(SEQN) |> 
  summarize(across(-PAXDAYM, ~mean(.x, na.rm = TRUE)),
            n_valid_days = n(),
            .groups = "drop") |> 
  mutate(across(.cols = everything(), ~if_else(is.nan(.x), NA, .x)))



joined = valid_actinet |> full_join(covars, by = "SEQN") 

joined_summ = valid_summarized |> full_join(covars, by = "SEQN") 

write_rds(joined, here::here("results", "daily_df_joined.rds"))
write_rds(joined_summ, here::here("results", "subj_df_joined.rds"))


subj_incl = 
  joined_summ |> 
  filter(n_valid_days >= 3, age_in_years_at_screening >= 18) |> 
  mutate(cat_race =
           case_when(race_hispanic_origin == "Non-Hispanic White" ~ "NH White",
                     race_hispanic_origin == "Non-Hispanic Black" ~ "NH Black",
                     race_hispanic_origin %in% c("Other Hispanic", "Mexican American") ~ "Hispanic",
                     .default = "Other"),
         cat_race = factor(cat_race, levels = c("NH White", "NH Black", "Hispanic", "Other")),
         wt_4yr = full_sample_2_year_mec_exam_weight / 2,
         wt_4yr_norm= wt_4yr / mean(wt_4yr),
         cat_age = factor(cat_age, levels = c("[18,30)", "[30,40)", "[40,50)", 
                                              "[50,60)", "[60,70)", "[70,80)", "[80,Inf]"),
                          labels = c("[18,30)", "[30,40)", "[40,50)", 
                                     "[50,60)", "[60,70)", "[70,80)", "80+")),
         cat_age_coarse = case_when(
             cat_age %in% c("[70,80)", "80+") ~ "70+",
             .default = cat_age
           ),
         cat_bmi = factor(cat_bmi, levels = c("Underweight", "Normal", "Overweight", "Obese")), 
         cat_bmi_coarse = case_when(
           cat_bmi %in% c("Underweight", "Normal") ~ "Underweight/Normal",
           cat_bmi %in% c("Overweight", "Obese") ~ "Overweight/Obese",
           .default = cat_bmi
         ),
         cat_bmi_coarse = factor(cat_bmi_coarse, levels = c("Underweight/Normal", "Overweight/Obese")))




write_rds(subj_incl, here::here("results", "subj_df_include.rds"))

## sensitivity 

valid_actinet_intersect = 
  valid |> 
  select(SEQN, PAXDAYM, contains("v3"), contains("nhanes"), steps) |> 
  rename_with(.cols = contains("v3"), ~sub("v3.*", "", .x))

valid_summarized_intersect = 
  valid_actinet_intersect |> 
  group_by(SEQN) |> 
  summarize(across(-PAXDAYM, ~mean(.x, na.rm = TRUE)),
            n_valid_days = n(),
            .groups = "drop") |> 
  mutate(across(.cols = everything(), ~if_else(is.nan(.x), NA, .x)))



joined = valid_actinet_intersect |> full_join(covars, by = "SEQN") 

joined_summ = valid_summarized_intersect |> full_join(covars, by = "SEQN") 

write_rds(joined, here::here("results", "daily_df_joined_sens.rds"))
write_rds(joined_summ, here::here("results", "subj_df_joined_sens.rds"))


subj_incl = 
  joined_summ |> 
  filter(n_valid_days >= 3, age_in_years_at_screening >= 18) |> 
  mutate(cat_race =
           case_when(race_hispanic_origin == "Non-Hispanic White" ~ "NH White",
                     race_hispanic_origin == "Non-Hispanic Black" ~ "NH Black",
                     race_hispanic_origin %in% c("Other Hispanic", "Mexican American") ~ "Hispanic",
                     .default = "Other"),
         cat_race = factor(cat_race, levels = c("NH White", "NH Black", "Hispanic", "Other")),
         wt_4yr = full_sample_2_year_mec_exam_weight / 2,
         wt_4yr_norm= wt_4yr / mean(wt_4yr),
         cat_age = factor(cat_age, levels = c("[18,30)", "[30,40)", "[40,50)", 
                                              "[50,60)", "[60,70)", "[70,80)", "[80,Inf]"),
                          labels = c("[18,30)", "[30,40)", "[40,50)", 
                                     "[50,60)", "[60,70)", "[70,80)", "80+")),
         cat_age_coarse = case_when(
           cat_age %in% c("[70,80)", "80+") ~ "70+",
           .default = cat_age
         ),
         cat_bmi = factor(cat_bmi, levels = c("Underweight", "Normal", "Overweight", "Obese")), 
         cat_bmi_coarse = case_when(
           cat_bmi %in% c("Underweight", "Normal") ~ "Underweight/Normal",
           cat_bmi %in% c("Overweight", "Obese") ~ "Overweight/Obese",
           .default = cat_bmi
         ),
         cat_bmi_coarse = factor(cat_bmi_coarse, levels = c("Underweight/Normal", "Overweight/Obese"))) |> 
  rename(mims_sed = mims_sed_,
         mims_light = mims_light_,
         mims_mv = mims_mv_)



write_rds(subj_incl, here::here("results", "subj_df_include_sens.rds"))
