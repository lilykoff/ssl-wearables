## analyze preds
library(dplyr)
library(readr)
library(future)
library(furrr)
## get daily summaries from actinet/NHANES 


joined_files = list.files(here::here("results", "nhanes_joined_actinet"), 
                          recursive = TRUE,
                          full.names = TRUE)



# f = joined_files[1]
# f = joined_files[grepl("62163", joined_files)]
get_daily_summary = function(f) {
  # first remove flags and nonwear 
  temp = read_csv(f) %>% 
    select(SEQN, minute, PAXDAYM, PAXMTSM, PAXFLGSM, PAXPREDM, contains("steps"), 
           actinet_min) %>% 
    mutate(across(c(contains("actinet"), contains("steps"), PAXPREDM, PAXMTSM), ~if_else(!is.na(PAXFLGSM), NA, .x)),
           across(c(contains("actinet"), contains("steps"), PAXMTSM), ~if_else(PAXPREDM == 3 & !is.na(PAXPREDM), NA, .x))) |> 
    mutate(actinet_min_mod = if_else(PAXPREDM == 1 & actinet_min == "sleep", "sed", actinet_min)) |>  ## actinet modified 
    mutate(PAXMTSM = if_else(PAXMTSM < 0, NA_real_, PAXMTSM))
  

  temp %>% 
    group_by(SEQN, PAXDAYM) %>% 
    summarize(actinet_light = sum(actinet_min == "light", na.rm = TRUE),
              actinet_sed = sum(actinet_min == "sed", na.rm = TRUE),
              actinet_mv = sum(actinet_min == "mv", na.rm = TRUE),
              actinet_sleep = sum(actinet_min == "sleep", na.rm = TRUE),
              actinet_light_mod = sum(actinet_min_mod == "light", na.rm = TRUE),
              actinet_sed_mod = sum(actinet_min_mod == "sed", na.rm = TRUE),
              actinet_mv_mod = sum(actinet_min_mod == "mv", na.rm = TRUE),
              actinet_sleep_mod = sum(actinet_min_mod == "sleep", na.rm = TRUE),
              nhanes_wake = sum(PAXPREDM == 1, na.rm = TRUE),
              nhanes_sleep = sum(PAXPREDM == 2, na.rm = TRUE),
              nhanes_wear = sum(PAXPREDM != 3, na.rm = TRUE),
              nhanes_mims = sum(PAXMTSM, na.rm = TRUE),
              nhanes_flagged = sum(!is.na(PAXFLGSM)), 
              steps = sum(scssl_steps, na.rm = TRUE),
              steps_sed = sum(scssl_steps[actinet_min == "sed"], na.rm = TRUE),
              steps_light = sum(scssl_steps[actinet_min == "light"], na.rm = TRUE),
              steps_mv = sum(scssl_steps[actinet_min == "mv"], na.rm = TRUE),
              steps_sed_mod = sum(scssl_steps[actinet_min_mod == "sed"], na.rm = TRUE),
              steps_light_mod = sum(scssl_steps[actinet_min_mod == "light"], na.rm = TRUE),
              steps_mv_mod = sum(scssl_steps[actinet_min_mod == "mv"], na.rm = TRUE),
              mims_sed = sum(PAXMTSM[actinet_min == "sed"], na.rm = TRUE),
              mims_light = sum(PAXMTSM[actinet_min =="light"], na.rm = TRUE),
              mims_mv = sum(PAXMTSM[actinet_min == "mv"], na.rm = TRUE),
              mims_sed_mod = sum(PAXMTSM[actinet_min_mod == "sed"], na.rm = TRUE),
              mims_light_mod = sum(PAXMTSM[actinet_min_mod =="light"], na.rm = TRUE),
              mims_mv_mod = sum(PAXMTSM[actinet_min_mod == "mv"], na.rm = TRUE),
              nonzero_mims = sum(PAXMTSM > 0, na.rm = TRUE),
              .groups = "drop") 
}

# get_daily_summary(joined_files[1])
plan(multisession, workers = parallelly::availableCores() - 1)
summary_df = future_map_dfr(.x = joined_files, .f = get_daily_summary) %>%
  mutate(SEQN = as.character(SEQN))

write_csv(summary_df, here::here("results", "nhanes_daily_summaries_actinet.csv.gz"))
