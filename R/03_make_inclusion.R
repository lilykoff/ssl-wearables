### 

library(tidyverse) 
source(here::here("R", "reweight_accel.R"))
source(here::here("R", "ac_helpers.R"))

make_subj_incl = function(joined_summ, days_incl = 3) {
  d = joined_summ |> 
    filter(n_valid_days >= days_incl, age_in_years_at_screening >= 18) |> 
    mutate(cat_race =
             case_when(race_hispanic_origin == "Non-Hispanic White" ~ "NH White",
                       race_hispanic_origin == "Non-Hispanic Black" ~ "NH Black",
                       race_hispanic_origin %in% c("Other Hispanic", "Mexican American") ~ "Hispanic",
                       .default = "Other"),
           cat_race = factor(cat_race, levels = c("NH White", "NH Black", "Hispanic", "Other")),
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
  
  # post-stratification for accelerometer non-participation: cycle x gender x race x age
  # relative to ALL MEC-examined adults in `covars`
  d = reweight_accel(d, full = covars)
  d |> 
    mutate(wt_4yr = if (use_reweight) wt_4yr_adj else wt_4yr_unadj,
           wt_4yr_norm = if (use_reweight) wt_4yr_adj_norm else wt_4yr_unadj_norm) |> 
    select(-wt_4yr_adj, -wt_4yr_adj_norm, -wt_2yr_unadj, -wt_2yr_adj)
}

# TRUE: wt_4yr / wt_4yr_norm are the accelerometer-nonparticipation-adjusted weights
# (unadjusted versions are kept as wt_4yr_unadj / wt_4yr_unadj_norm)
use_reweight = TRUE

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

if (!file.exists(here::here("data", "nhanes_AC.csv.xz"))) {
  url = "https://physionet.org/files/minute-level-step-count-nhanes/1.0.3/csv/nhanes_1440_AC.csv.xz?download"
  download.file(url, here::here("data", "nhanes_AC.csv.xz"))
}

covars = read_rds(here::here("data", "covariates_accel_mortality_df.rds")) 

covars = 
  covars |> 
  select(SEQN, data_release_cycle, gender, cat_education, age_in_years_at_screening, race_hispanic_origin,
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

### activity counts (AC) and log10 AC on valid days: total and by ActiNet state
### (original = ac_sed etc., modified = ac_sedv3 etc.). Cached in results/ac_daily.rds
ac_daily = make_ac_daily(valid_key)

valid = valid |> 
  left_join(ac_daily |> mutate(SEQN = as.character(SEQN)), by = c("SEQN", "PAXDAYM"))
stopifnot(!anyNA(valid$ac))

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



subj_incl = make_subj_incl(joined_summ)

write_rds(subj_incl, here::here("results", "subj_df_include.rds"))

## sensitivity 

valid_actinet_intersect = 
  valid |> 
  select(SEQN, PAXDAYM, contains("v3"), contains("nhanes"), steps, ac, log_ac) |> 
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


subj_incl = make_subj_incl(joined_summ)

write_rds(subj_incl, here::here("results", "subj_df_include_sens.rds"))
