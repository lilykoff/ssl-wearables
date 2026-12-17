

library(tidyverse)
library(gtsummary)
library(survey)
# https://cran.r-project.org/web//packages//oaxaca/vignettes/oaxaca.pdf
daily = read_rds(here::here("results", "daily_df_joined.rds"))
subj = read_rds(here::here("results", "subj_df_joined.rds"))

subj |> colnames()
subj |> filter(valid_accel, age_in_years_at_screening >= 18)
subj |> filter(n_valid_days >= 3, age_in_years_at_screening >= 18) 
### 8664 to match old paper 

### unweighted

subj_incl = 
  subj |> 
  filter(n_valid_days >= 3, age_in_years_at_screening >= 18) |> 
  mutate(cat_race =
           case_when(race_hispanic_origin == "Non-Hispanic White" ~ "NH White",
                     race_hispanic_origin == "Non-Hispanic Black" ~ "NH Black",
                     race_hispanic_origin %in% c("Other Hispanic", "Mexican American") ~ "Hispanic",
                     .default = "Other"),
         cat_race = factor(cat_race, levels = c("NH White", "NH Black", "Hispanic", "Other"))) |> 
  mutate(wt_4yr = full_sample_2_year_mec_exam_weight / 2,
         wt_4yr_norm= wt_4yr / mean(wt_4yr))

write_rds(subj_incl, here::here("results", "subj_df_include.rds"))

## make survey object 
svy_df = svydesign(data=subj_incl, id=~masked_variance_pseudo_psu, strata=~masked_variance_pseudo_stratum,
                   weights=~wt_4yr_norm, nest=TRUE)    

svy_df |> 
  tbl_svysummary(include = c(n_valid_days, gender, data_release_cycle, walmsley_sed, walmsley_sleep, walmsley_light, walmsley_mv, steps, age_in_years_at_screening,
                             race_hispanic_origin, cat_bmi),
                 by = gender, 
                 statistic = list(all_continuous() ~ "{mean} ({sd})"))


