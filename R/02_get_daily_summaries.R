## analyze preds
library(dplyr)
library(readr)
library(future)
library(furrr)
## get daily summaries 


joined_files = list.files(here::here("results", "nhanes_joined"), 
                          recursive = TRUE,
                          full.names = TRUE)


# x = read_csv(joined_files[1])
# table(x$pred_hmm_walmsley, x$pred_walmsley)
# unique(x$pred_hmm_walmsley)
# unique(x$pred_hmm_willetts)
## make 1440 
f = joined_files[1]

get_daily_summary = function(f) {
  # first remove flags and nonwear 
  temp = read_csv(f) %>% 
    select(seqn, minute, PAXDAYM, PAXMTSM, PAXFLGSM, PAXPREDM, contains("steps"), 
           pred_hmm_walmsley, pred_hmm_willetts) %>% 
    mutate(across(c(contains("hmm"), contains("steps"), PAXPREDM), ~if_else(!is.na(PAXFLGSM), NA, .x)),
           across(c(contains("hmm"), contains("steps")), ~if_else(PAXPREDM == 3 & !is.na(PAXPREDM), NA, .x)))
  
  temp %>% 
    group_by(seqn, PAXDAYM) %>% 
    summarize(walmsley_light = sum(pred_hmm_walmsley == "light", na.rm = TRUE),
              walmsley_sed = sum(pred_hmm_walmsley == "sedentary", na.rm = TRUE),
              walmsley_sleep = sum(pred_hmm_walmsley == "sleep", na.rm = TRUE),
              walmsley_mv = sum(pred_hmm_walmsley == "moderate-vigorous", na.rm = TRUE),
              willetts_cycling = sum(pred_hmm_willetts == "bicycling", na.rm = TRUE),
              willetts_mixed = sum(pred_hmm_willetts == "mixed", na.rm = TRUE),
              willetts_sitstand = sum(pred_hmm_willetts == "sit-stand", na.rm = TRUE),
              willetts_sleep = sum(pred_hmm_willetts == "sleep", na.rm = TRUE),
              willetts_vehicle = sum(pred_hmm_willetts == "vehicle", na.rm = TRUE),
              willetts_walk = sum(pred_hmm_willetts == "walking", na.rm = TRUE),
              nhanes_wake = sum(PAXPREDM == 1, na.rm = TRUE),
              nhanes_sleep = sum(PAXPREDM == 2, na.rm = TRUE),
              nhanes_wear = sum(PAXPREDM != 3, na.rm = TRUE),
              nhanes_mims = sum(PAXMTSM, na.rm = TRUE),
              nhanes_flagged = sum(!is.na(PAXFLGSM)), 
              steps = sum(scssl_steps, na.rm = TRUE),
              steps_sed = sum(scssl_steps[pred_hmm_walmsley == "sedentary"]),
              steps_light = sum(scssl_steps[pred_hmm_walmsley == "light"]),
              steps_walmsleysleep = sum(scssl_steps[pred_hmm_walmsley == "sleep"]),
              steps_mv = sum(scssl_steps[pred_hmm_walmsley == "moderate-vigorous"]),
              steps_cycling = sum(scssl_steps[pred_hmm_willetts == "bicycling"]),
              steps_mixed = sum(scssl_steps[pred_hmm_willetts == "mixed"]),
              steps_sitstand = sum(scssl_steps[pred_hmm_willetts == "sit-stand"]),
              steps_willettssleep = sum(scssl_steps[pred_hmm_willetts == "sleep"]),
              steps_vehicle = sum(scssl_steps[pred_hmm_willetts == "vehicle"]),
              steps_walking = sum(scssl_steps[pred_hmm_willetts == "walking"]),
              mims_sed = sum(PAXMTSM[pred_hmm_walmsley == "sedentary"]),
              mims_light = sum(PAXMTSM[pred_hmm_walmsley == "light"]),
              mims_mv = sum(PAXMTSM[pred_hmm_walmsley == "moderate-vigorous"]),
              mims_cycling = sum(PAXMTSM[pred_hmm_willetts == "cycling"]),
              mims_mixed = sum(PAXMTSM[pred_hmm_willetts == "mixed"]),
              mims_vehicle = sum(PAXMTSM[pred_hmm_willetts == "vehicle"]),
              mims_walk = sum(PAXMTSM[pred_hmm_willetts == "walking"]),
              mims_sitstand = sum(PAXMTSM[pred_hmm_willetts == "sitstand"]),
              .groups = "drop") 
}

get_daily_summary(joined_files[1])
plan(multisession, workers = parallelly::availableCores() - 1)
summary_df = future_map_dfr(.x = joined_files, .f = get_daily_summary) %>% 
  rename(SEQN = seqn) %>% 
  mutate(SEQN = as.character(SEQN))

write_csv(summary_df, here::here("results", "nhanes_daily_summaries.csv.gz"))
