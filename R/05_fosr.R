library(tidyverse)
library(svyfosr)
force = FALSE


if (!file.exists(here::here("results", "fosr_mims.rds")) || force ) {
  mims_sl = read_rds(here::here("data", "mims_1440_valid_persub.rds")) |>
    mutate(age_cat = cut(age_in_years_at_screening, breaks = c(0, 17, 29, 39, 49, 59, 69, Inf),
                         labels = c("<18", "18-29", "30-39", "40-49", "50-59", "60-69", "70+"))) |> 
    mutate(weight = full_sample_2_year_mec_exam_weight / 2) |> 
    dplyr::select(starts_with("min"), weight, age_cat, SEQN, cat_bmi, strata, psu, race_hispanic_origin, gender) |> 
    drop_na()
  
  mims_mat = mims_sl |>
    dplyr::select(starts_with("min")) |>
    as.matrix()
  
  mims_sl = mims_sl |> 
    dplyr::select(-starts_with("min")) |>
    mutate(y_mat = mims_mat)
  
  model_fit = svyfosr::svyfui(y_mat ~ gender + age_cat + race_hispanic_origin + cat_bmi,
                              data = mims_sl,
                              weights = weight,
                              family = gaussian(),
                              boot_type = "BRR",
                              num_boots = 500,
                              parallel = TRUE,
                              nknots_min = 20,
                              nknots_min_fpca = 35,
                              n_cores = parallelly::availableCores() - 1,
                              seed = 2213)
  
  write_rds(model_fit, here::here("results", "fosr_mims.rds"))
} else model_fit = read_rds(here::here("results", "fosr_mims.rds"))


if (!file.exists(here::here("results", "fosr_steps.rds")) || force ) {
  steps_sl = read_rds(here::here("data", "steps_1440_valid_persub.rds")) |>
    mutate(age_cat = cut(age_in_years_at_screening, breaks = c(0, 17, 29, 39, 49, 59, 69, Inf),
                         labels = c("<18", "18-29", "30-39", "40-49", "50-59", "60-69", "70+"))) |> 
    mutate(weight = full_sample_2_year_mec_exam_weight / 2) |> 
    dplyr::select(starts_with("min"), weight, age_cat, strata, psu, SEQN, cat_bmi, race_hispanic_origin, gender) |> 
    drop_na()
  
  steps_mat = steps_sl |>
    dplyr::select(starts_with("min")) |>
    as.matrix()
  
  steps_sl = steps_sl |> 
    dplyr::select(-starts_with("min")) |>
    mutate(y_mat = steps_mat)
  
  model_fit = svyfosr::svyfui(y_mat ~ gender + age_cat + race_hispanic_origin + cat_bmi,
                              data = steps_sl,
                              weights = weight,
                              family = gaussian(),
                              boot_type = "BRR",
                              num_boots = 500,
                              parallel = TRUE,
                              nknots_min = 20,
                              nknots_min_fpca = 35,
                              n_cores = parallelly::availableCores() - 1,
                              seed = 2213)
  
  write_rds(model_fit, here::here("results", "fosr_steps.rds"))
} else model_fit_steps = read_rds(here::here("results", "fosr_steps.rds"))
