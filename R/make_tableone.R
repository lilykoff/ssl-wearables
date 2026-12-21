library(tidyverse)
library(gtsummary)
library(survey)

subj_incl = read_rds(here::here("results", "subj_df_include.rds"))

## make survey object 
svy_df = svydesign(data=subj_incl, id=~masked_variance_pseudo_psu, strata=~masked_variance_pseudo_stratum,
                   weights=~wt_4yr_norm, nest=TRUE)    

svy_df |> 
  tbl_svysummary(include = c(n_valid_days, gender, data_release_cycle, 
                             actinet_sed, actinet_sleep, actinet_light, actinet_mv, 
                             steps, cat_age,
                             race_hispanic_origin, cat_bmi),
                 by = gender, 
                 statistic = list(all_continuous() ~ "{mean} ({sd})"))
## as latex 

svy_df |> 
  tbl_svysummary(include = c(n_valid_days, gender, data_release_cycle, 
                             actinet_sed, actinet_sleep, actinet_light, actinet_mv, 
                             steps, cat_age, nhanes_mims,
                             race_hispanic_origin, cat_bmi),
                 by = gender, 
                 statistic = list(all_continuous() ~ "{mean} ({sd})")) |> 
  kableExtra::kable(format = "latex", booktabs = TRUE) |> 
  kableExtra::kable_styling(latex_options = c("hold_position")) 



## add comparison -- sensitivity 

subj_incl_sens = read_rds(here::here("results", "subj_df_include_sens.rds"))
joined = 
  left_join(subj_incl, 
            subj_incl_sens |> select(SEQN, contains("actinet")) |> rename_with(.cols = contains("actinet"), ~paste0(.x, "_sens")), by = "SEQN") |>
  select(SEQN, contains("actinet"), gender, masked_variance_pseudo_psu, masked_variance_pseudo_stratum, wt_4yr_norm)  

joined = 
  joined |> 
  pivot_longer(cols = contains("actinet")) |> 
  mutate(type = if_else(grepl("sens", name), "Sensitivity", "Original"),
         name = sub("\\_sens.*", "", name)) |> 
  pivot_wider(names_from = name, values_from = value)

svy_df = svydesign(data=joined, id=~masked_variance_pseudo_psu, strata=~masked_variance_pseudo_stratum,
                   weights=~wt_4yr_norm, nest=TRUE)    

svy_df |> 
  tbl_svysummary(include = c(contains("actinet")),
                 by = type,
                 statistic = list(all_continuous() ~ "{mean} ({sd})")) 


