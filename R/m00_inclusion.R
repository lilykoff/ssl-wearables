library(tidyverse)
## get numbers for inclusion diagram 
covars = read_rds(here::here("data", "covariates_accel_mortality_df.rds")) 
include = read_rds(here::here("results", "subj_df_include.rds")) 

nrow(covars) ## start 
# [1] 19931

# some people don't have any accelerometry 
has_accel = covars |> filter(has_accel) |> pull(SEQN)
has_accel_g = covars |> filter(has_accel, data_release_cycle == 7) |> pull(SEQN); length(has_accel_g)
has_accel_h = covars |> filter(has_accel, data_release_cycle == 8) |> pull(SEQN); length(has_accel_h)

length(has_accel) 
# [1] 14693
# excluded: 
nrow(covars) - length(has_accel)
# [1] 5238

valid_key = read_rds(here::here("results", "valid_day_key.rds"))

three_days = 
  valid_key |> 
  group_by(SEQN) |> 
  count() |> 
  filter(n >= 3) |> 
  pull(SEQN) 

length(three_days)
# [1] 12517
length(has_accel) - length(three_days) 
# [1] 2176


## older than 18
older_18_all = 
  covars |> 
  filter(age_in_years_at_screening >= 18) |> 
  pull(SEQN)

older_18 = intersect(older_18_all, three_days)

length(older_18)
# [1] 8664
length(three_days)  - length(older_18)
# [1] 3853

## missing any covariates
include |> 
  filter(is.na(cat_bmi_coarse)) |> 
  nrow()


