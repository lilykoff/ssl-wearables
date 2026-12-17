library(tidyverse)
library(gtsummary)
library(survey)

subj_incl = read_rds(here::here("results", "subj_df_include.rds"))

## make survey object 
svy_df = svydesign(data=subj_incl, id=~masked_variance_pseudo_psu, strata=~masked_variance_pseudo_stratum,
                   weights=~wt_4yr_norm, nest=TRUE)    

svy_df |> 
  tbl_svysummary(include = c(n_valid_days, gender, data_release_cycle, 
                             walmsley_sed, walmsley_sleep, walmsley_light, walmsley_mv, 
                             steps, cat_age,
                             race_hispanic_origin, cat_bmi),
                 by = gender, 
                 statistic = list(all_continuous() ~ "{mean} ({sd})"))
## as latex 

svy_df |> 
  tbl_svysummary(include = c(n_valid_days, gender, data_release_cycle, 
                             walmsley_sed, walmsley_sleep, walmsley_light, walmsley_mv, 
                             steps, cat_age,
                             race_hispanic_origin, cat_bmi),
                 by = gender, 
                 statistic = list(all_continuous() ~ "{mean} ({sd})")) |> 
  kableExtra::kable(format = "latex", booktabs = TRUE) |> 
  kableExtra::kable_styling(latex_options = c("hold_position")) 
  add_header_above(c("Observation" = 2, "Solar" = 2, "Weather" = 2))




