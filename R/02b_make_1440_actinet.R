library(dplyr)
library(readr)
library(future)
library(furrr)
force = force2 = FALSE
force3 = TRUE
joined_files = list.files(here::here("results", "nhanes_joined_actinet"), 
                          recursive = TRUE,
                          full.names = TRUE)


# x = read_csv(joined_files[1])
# table(x$pred_hmm_walmsley, x$pred_walmsley)
# unique(x$pred_hmm_walmsley)
# unique(x$pred_hmm_willetts)
## make 1440 
f = joined_files[1]
# variable = "pred_hmm_walmsley"


get_wide = function(f, variable, flags_remove = TRUE) {
  temp = read_csv(f) %>% 
    select(SEQN, minute, PAXDAYM, PAXDAYWM, all_of(variable), PAXFLGSM) %>% 
    mutate(start = lubridate::floor_date(minute, unit = "days"),
           min = as.numeric(difftime(minute, start, units = "mins")) + 1,
           min = paste0("min_", sprintf("%04d", min))) 
  
  if (flags_remove) {
    temp = temp %>% 
      mutate(across(all_of(variable), ~ if_else(!is.na(PAXFLGSM), NA, .x)))
  }
  
  temp = temp %>% 
    select(-c(minute, start, PAXFLGSM))
  
  
  temp %>% tidyr::pivot_wider(
    names_from = min,
    values_from = all_of(variable),
    names_sort = TRUE
  )
}

if(!file.exists(here::here("results", "nhanes_1440_actinet.csv.gz")) || force) {
  plan(multisession, workers = parallelly::availableCores() - 1)
  dat_1440_actinet = future_map_dfr(.x = joined_files, 
                                    .f = get_wide,
                                    variable = "actinet_min") %>% 
    mutate(SEQN = as.character(SEQN))
  
  write_csv(dat_1440_actinet, here::here("results", "nhanes_1440_actinet.csv.gz"))
  haven::write_xpt(dat_1440_actinet, here::here("results", "nhanes_1440_actinet.xpt"))
  
  rm(dat_1440_actinet)
  gc() 
  
}


get_wide_sens = function(f, variable, flags_remove = TRUE) {
  temp = read_csv(f) %>% 
    select(SEQN, minute, PAXDAYM, PAXDAYWM, all_of(variable), PAXFLGSM, PAXPREDM) %>% 
    mutate(start = lubridate::floor_date(minute, unit = "days"),
           min = as.numeric(difftime(minute, start, units = "mins")) + 1,
           min = paste0("min_", sprintf("%04d", min))) 
  
  if (flags_remove) {
    temp = temp %>% 
      mutate(across(all_of(variable), ~ if_else(!is.na(PAXFLGSM), NA, .x)))
  }
  
  
  
  temp = temp %>% 
    mutate(actinet_min = case_when(
      PAXPREDM == 2 ~ "sleep",
      .default = actinet_min
    ))
  
  temp = temp %>% 
    select(-c(minute, start, PAXFLGSM, PAXPREDM))
  
  
  temp %>% tidyr::pivot_wider(
    names_from = min,
    values_from = all_of(variable),
    names_sort = TRUE
  )
}

if(!file.exists(here::here("results", "nhanes_1440_actinet_v2.csv.gz")) || force2) {
  plan(multisession, workers = parallelly::availableCores() - 1)
  dat_1440_actinet = future_map_dfr(.x = joined_files, 
                                    .f = get_wide_sens,
                                    variable = "actinet_min") %>% 
    mutate(SEQN = as.character(SEQN))
  
  plan(sequential)
  
  write_csv(dat_1440_actinet, here::here("results", "nhanes_1440_actinet_v2.csv.gz"))
  haven::write_xpt(dat_1440_actinet, here::here("results", "nhanes_1440_actinet_v2.xpt"))
  
  rm(dat_1440_actinet)
  gc() 
}


get_wide_sens = function(f, variable, flags_remove = TRUE) {
  temp = read_csv(f) %>% 
    select(SEQN, minute, PAXDAYM, PAXDAYWM, all_of(variable), PAXFLGSM, PAXPREDM) %>% 
    mutate(start = lubridate::floor_date(minute, unit = "days"),
           min = as.numeric(difftime(minute, start, units = "mins")) + 1,
           min = paste0("min_", sprintf("%04d", min))) 
  
  if (flags_remove) {
    temp = temp %>% 
      mutate(across(all_of(variable), ~ if_else(!is.na(PAXFLGSM), NA, .x)))
  }
  
  
  
  temp = temp %>% 
    mutate(actinet_min = case_when(
      PAXPREDM == 1 & actinet_min == "sleep" ~ "sed",
      .default = actinet_min
    ))
  
  temp = temp %>% 
    select(-c(minute, start, PAXFLGSM, PAXPREDM))
  
  
  temp %>% tidyr::pivot_wider(
    names_from = min,
    values_from = all_of(variable),
    names_sort = TRUE
  )
}

if(!file.exists(here::here("results", "nhanes_1440_actinet_v3.csv.gz")) || force3) {
  plan(multisession, workers = parallelly::availableCores() - 1)
  dat_1440_actinet = future_map_dfr(.x = joined_files, 
                                    .f = get_wide_sens,
                                    variable = "actinet_min") %>% 
    mutate(SEQN = as.character(SEQN))
  
  plan(sequential)
  
  write_csv(dat_1440_actinet, here::here("results", "nhanes_1440_actinet_v3.csv.gz"))
  haven::write_xpt(dat_1440_actinet, here::here("results", "nhanes_1440_actinet_v3.xpt"))
  
  rm(dat_1440_actinet)
  gc() 
}

