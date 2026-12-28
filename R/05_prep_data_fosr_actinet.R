library(tidyverse)

force1 = force2 = FALSE
out = c(here::here("data", "sed_hour_valid_persub.rds"),
        here::here("data", "light_hour_valid_persub.rds"),
        here::here("data", "mvpa_hour_valid_persub.rds"))
if (!all(file.exists(out)) || force1) {
  walmsley = read_csv(here::here("results", "nhanes_1440_actinet.csv.gz"),
                      col_types = cols(SEQN = col_character()))
  
  covars = read_rds(here::here("data", "covariates_accel_mortality_df.rds")) |> 
    select(SEQN, data_release_cycle, gender, age_in_years_at_screening, race_hispanic_origin,
           full_sample_2_year_mec_exam_weight, cat_bmi,
           contains("stratum"), contains("psu"), standing_height_cm)
  
  valid_days = read_rds(here::here("results", "valid_day_key.rds"))
  df_include = read_rds(here::here("results", "subj_df_include.rds")) |> 
    select(SEQN, data_release_cycle, gender, cat_age, cat_race, cat_age_coarse, cat_bmi_coarse, cat_bmi, wt_4yr,
           wt_4yr_norm, contains("psu"), contains("stratum"))
  
  wear = read_csv(here::here("data", "nhanes_PAXPREDM.csv.xz"),
                  col_types = cols(SEQN = col_character()))
  wear_mat = wear %>% dplyr::select(starts_with("min")) %>% as.matrix()
  
  wear_mat_lgl = matrix(
    wear_mat_filt %in% c(1, 2, 4),
    nrow = nrow(wear_mat_filt),
    ncol = ncol(wear_mat_filt)
  )
  
  flags = read_csv(here::here("data", "nhanes_flags.csv.xz"),
                   col_types = cols(SEQN = col_character()))
  
  include_days =
    valid_days |> 
    filter(SEQN %in% df_include$SEQN)
  
  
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
    mutate(across(starts_with("min"), ~(.x == "sed") * 1))
  
  light = 
    walmsley_small |> 
    mutate(across(starts_with("min"), ~(.x == "light") * 1))
  
  mvpa = walmsley_small |> 
    mutate(across(starts_with("min"), ~(.x == "mv") * 1))
  
  sed_hour = 
    sed |> 
    pivot_longer(cols = starts_with("min")) |> 
    mutate(min = as.numeric(sub(".*min\\_", "", name)),
           hour = floor((min-1)/30) + 1) |> 
    group_by(hour, PAXDAYM, SEQN) |> 
    summarize(value = sum(value, na.rm = TRUE), .groups = "drop") |> 
    group_by(SEQN, hour) |> 
    summarize(value = mean(value, na.rm = TRUE), .groups = "drop") |> 
    pivot_wider(names_from = hour, values_from = value, names_prefix = "hhour_")
  
  light_hour = 
    light |> 
    pivot_longer(cols = starts_with("min")) |> 
    mutate(min = as.numeric(sub(".*min\\_", "", name)),
           hour = floor((min-1)/30) + 1) |> 
    group_by(hour, PAXDAYM, SEQN) |> 
    summarize(value = sum(value, na.rm = TRUE), .groups = "drop") |> 
    group_by(SEQN, hour) |> 
    summarize(value = mean(value, na.rm = TRUE), .groups = "drop") |> 
    pivot_wider(names_from = hour, values_from = value, names_prefix = "hhour_")
  
  
  mvpa_hour = 
    mvpa |> 
    pivot_longer(cols = starts_with("min")) |> 
    mutate(min = as.numeric(sub(".*min\\_", "", name)),
           hour = floor((min-1)/ 30) + 1) |> 
    group_by(hour, PAXDAYM, SEQN) |> 
    summarize(value = sum(value, na.rm = TRUE), .groups = "drop") |> 
    group_by(SEQN, hour) |> 
    summarize(value = mean(value, na.rm = TRUE), .groups = "drop") |> 
    pivot_wider(names_from = hour, values_from = value, names_prefix = "hhour_")
  
  
  
  sed_persub =
    sed_hour %>% mutate(SEQN = as.character(SEQN)) %>%
    left_join(df_include, by = "SEQN") %>%
    rename(psu = masked_variance_pseudo_psu, strata = masked_variance_pseudo_stratum) 
  
  
  
  light_persub =
    light_hour %>% mutate(SEQN = as.character(SEQN)) %>%
    left_join(df_include, by = "SEQN") %>%
    rename(psu = masked_variance_pseudo_psu, strata = masked_variance_pseudo_stratum) 
  
  
  mvpa_persub =
    mvpa_hour %>% mutate(SEQN = as.character(SEQN)) %>%
    left_join(df_include, by = "SEQN") %>%
    rename(psu = masked_variance_pseudo_psu, strata = masked_variance_pseudo_stratum) 
  
  
  write_rds(sed_persub, here::here("data", "sed_hour_valid_persub.rds"))
  write_rds(light_persub, here::here("data", "light_hour_valid_persub.rds"))
  write_rds(mvpa_persub, here::here("data", "mvpa_hour_valid_persub.rds"))
  
}

out = c(here::here("data", "sed_hour_valid_persub_mod.rds"))

if (!file.exists(out) || force2) {
  walmsley = read_csv(here::here("results", "nhanes_1440_actinet_mod.csv.gz"),
                      col_types = cols(SEQN = col_character()))
  
  covars = read_rds(here::here("data", "covariates_accel_mortality_df.rds")) |> 
    select(SEQN, data_release_cycle, gender, age_in_years_at_screening, race_hispanic_origin,
           full_sample_2_year_mec_exam_weight, cat_bmi,
           contains("stratum"), contains("psu"), standing_height_cm)
  
  valid_days = read_rds(here::here("results", "valid_day_key.rds"))
  df_include = read_rds(here::here("results", "subj_df_include.rds")) |> 
    select(SEQN, data_release_cycle, gender, cat_age, cat_race, cat_age_coarse, cat_bmi_coarse, cat_bmi, wt_4yr,
           wt_4yr_norm, contains("psu"), contains("stratum"))
  
  wear = read_csv(here::here("data", "nhanes_PAXPREDM.csv.xz"),
                  col_types = cols(SEQN = col_character()))
  wear_mat = wear %>% dplyr::select(starts_with("min")) %>% as.matrix()
  wear_mat_lgl = matrix(
    wear_mat_filt %in% c(1, 2, 4),
    nrow = nrow(wear_mat_filt),
    ncol = ncol(wear_mat_filt)
  )
  flags = read_csv(here::here("data", "nhanes_flags.csv.xz"),
                   col_types = cols(SEQN = col_character()))
  
  include_days =
    valid_days |> 
    filter(SEQN %in% df_include$SEQN)
  
  
  walmsley = walmsley |> right_join(wear |> dplyr::select(SEQN, PAXDAYM))
  walmsley_mat = walmsley |> dplyr::select(starts_with("min")) |> as.matrix()
  
  # replace w/ NA if nonwear 
  walmsley_mat[!wear_mat_lgl] <- NA_real_
  
  
  walmsley = walmsley |> dplyr::select(-starts_with("min")) |> 
    bind_cols(walmsley_mat)
  
  walmsley_small =
    walmsley %>%
    right_join(include_days, by = c("SEQN", "PAXDAYM"))
  
  
  
  sed = 
    walmsley_small |> 
    mutate(across(starts_with("min"), ~(.x == "sed") * 1))
  
  
  
  sed_hour = 
    sed |> 
    pivot_longer(cols = starts_with("min")) |> 
    mutate(min = as.numeric(sub(".*min\\_", "", name)),
           hour = floor((min-1)/30) + 1) |> 
    group_by(hour, PAXDAYM, SEQN) |> 
    summarize(value = sum(value, na.rm = TRUE), .groups = "drop") |> 
    group_by(SEQN, hour) |> 
    summarize(value = mean(value, na.rm = TRUE), .groups = "drop") |> 
    pivot_wider(names_from = hour, values_from = value, names_prefix = "hhour_")
  
  
  
  
  
  sed_persub =
    sed_hour %>% mutate(SEQN = as.character(SEQN)) %>%
    left_join(df_include, by = "SEQN") %>%
    rename(psu = masked_variance_pseudo_psu, strata = masked_variance_pseudo_stratum) 
  
  
  
  write_rds(sed_persub, here::here("data", "sed_hour_valid_persub_mod.rds"))
  
}







