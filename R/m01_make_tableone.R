library(tidyverse)
library(gtsummary)
library(survey)
rm(list = ls())
dir.create(here::here("tables"), showWarnings = FALSE)

# write out tables 

subj_incl = read_rds(here::here("results", "subj_df_include.rds"))
subj_incl_mod = read_rds(here::here("results", "subj_df_include_mod.rds"))


subj_incl_joined = 
  subj_incl |> 
  left_join(subj_incl_mod |> select(SEQN, sactinet_sleep = actinet_sleep, sactinet_sed = actinet_sed))


svy_df = svydesign(data=subj_incl_joined, id=~masked_variance_pseudo_psu, strata=~masked_variance_pseudo_stratum,
                   weights=~wt_4yr_norm, nest=TRUE)    
# print table
svy_df |> 
  tbl_svysummary(include = c(n_valid_days, gender, data_release_cycle, 
                             actinet_sleep, sactinet_sleep, actinet_sed, sactinet_sed, 
                             actinet_light, actinet_mv, 
                             steps, nhanes_mims, ac, cat_age,
                             race_hispanic_origin, cat_bmi),
                 by = gender, 
                 statistic = list(all_continuous() ~ "{mean} ({sd})"))

# save table
table1 = svy_df |> 
  tbl_svysummary(include = c(n_valid_days, gender, data_release_cycle, 
                             actinet_sleep, sactinet_sleep, actinet_sed, sactinet_sed, 
                             actinet_light, actinet_mv, 
                             steps, nhanes_mims, ac, cat_age,
                             race_hispanic_origin, cat_bmi, standing_height_cm),
                 by = gender, 
                 statistic = list(all_continuous() ~ "{mean} ({sd})")) |> 
  kableExtra::kable(format = "latex", booktabs = TRUE) |> 
  kableExtra::kable_styling(latex_options = c("hold_position")) 

writeLines(as.character(table1), here::here("tables", "table1.tex"))


