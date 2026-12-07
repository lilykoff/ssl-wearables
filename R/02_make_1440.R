library(dplyr)
library(readr)
library(future)
library(furrr)
joined_files = list.files(here::here("results", "nhanes_joined"), 
                          recursive = TRUE,
                          full.names = TRUE)


# x = read_csv(joined_files[1])
# table(x$pred_hmm_walmsley, x$pred_walmsley)
# unique(x$pred_hmm_walmsley)
# unique(x$pred_hmm_willetts)
## make 1440 
f = joined_files[1]
variable = "pred_hmm_walmsley"
get_wide = function(f, variable, flags_remove = TRUE) {
  temp = read_csv(f) %>% 
    select(seqn, minute, PAXDAYM, all_of(variable), PAXFLGSM) %>% 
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

plan(multisession, workers = parallelly::availableCores() - 1)
dat_1440_walmsley = future_map_dfr(.x = joined_files, 
                            .f = get_wide,
                            variable = "pred_hmm_walmsley") %>% 
  rename(SEQN = seqn) %>% 
  mutate(SEQN = as.character(SEQN))

write_csv(dat_1440_walmsley, here::here("results", "nhanes_1440_walmsley.csv.gz"))
haven::write_xpt(dat_1440_walmsley, here::here("results", "nhanes_1440_walmsley.xpt"))

rm(dat_1440_walmsley)
gc() 

dat_1440_willetts = future_map_dfr(.x = joined_files, 
                            .f = get_wide,
                            variable = "pred_hmm_willetts") %>% 
  rename(SEQN = seqn) %>% 
  mutate(SEQN = as.character(SEQN))

write_csv(dat_1440_willetts, here::here("results", "nhanes_1440_willetts.csv.gz"))
haven::write_xpt(dat_1440_willetts, here::here("results", "nhanes_1440_willetts.xpt"))

plan(sequential)
