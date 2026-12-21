## analyze preds
library(dplyr)
library(readr)
library(future)
library(furrr)
## get daily summaries 


joined_files = list.files(here::here("results", "nhanes_joined_actinet"), 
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
    select(SEQN, minute, PAXDAYM, PAXMTSM, PAXFLGSM, PAXPREDM, contains("steps"), 
           actinet_min) %>% 
    mutate(across(c(contains("actinet"), contains("steps"), PAXPREDM), ~if_else(!is.na(PAXFLGSM), NA, .x)),
           across(c(contains("actinet"), contains("steps")), ~if_else(PAXPREDM == 3 & !is.na(PAXPREDM), NA, .x))) |> 
    mutate(actinet_min_cons = if_else(PAXPREDM == 2, "sleep", actinet_min)) |> 
    mutate(PAXMTSM = if_else(PAXMTSM < 0, NA_real_, PAXMTSM))
  
  temp %>% 
    group_by(SEQN, PAXDAYM) %>% 
    summarize(actinet_light = sum(actinet_min == "light", na.rm = TRUE),
              actinet_sed = sum(actinet_min == "sed", na.rm = TRUE),
              actinet_mv = sum(actinet_min == "mv", na.rm = TRUE),
              actinet_sleep = sum(actinet_min == "sleep", na.rm = TRUE),
              actinet_lightv2 = sum(actinet_min_cons == "light", na.rm = TRUE),
              actinet_sedv2= sum(actinet_min_cons == "sed", na.rm = TRUE),
              actinet_mvv2 = sum(actinet_min_cons == "mv", na.rm = TRUE),
              actinet_sleepv2 = sum(actinet_min_cons == "sleep", na.rm = TRUE),
              nhanes_wake = sum(PAXPREDM == 1, na.rm = TRUE),
              nhanes_sleep = sum(PAXPREDM == 2, na.rm = TRUE),
              nhanes_wear = sum(PAXPREDM != 3, na.rm = TRUE),
              nhanes_mims = sum(PAXMTSM, na.rm = TRUE),
              nhanes_flagged = sum(!is.na(PAXFLGSM)), 
              steps = sum(scssl_steps, na.rm = TRUE),
              steps_sed = sum(scssl_steps[actinet_min == "sed"]),
              steps_light = sum(scssl_steps[actinet_min == "light"]),
              steps_walmsleysleep = sum(scssl_steps[actinet_min == "sleep"]),
              steps_mv = sum(scssl_steps[actinet_min == "mv"]),
              steps_sedv2 = sum(scssl_steps[actinet_min_cons == "sed"]),
              steps_lightv2 = sum(scssl_steps[actinet_min_cons == "light"]),
              steps_walmsleysleepv2 = sum(scssl_steps[actinet_min_cons == "sleep"]),
              steps_mvv2 = sum(scssl_steps[actinet_min_cons == "mv"]),
              mims_sed = sum(PAXMTSM[actinet_min == "sed"]),
              mims_light = sum(PAXMTSM[actinet_min =="light"]),
              mims_mv = sum(PAXMTSM[actinet_min == "mv"]),
              nonzero_mims = sum(PAXMTSM > 0, na.rm = TRUE),
              .groups = "drop") 
}

get_daily_summary(joined_files[1])
plan(multisession, workers = parallelly::availableCores() - 1)
summary_df = future_map_dfr(.x = joined_files, .f = get_daily_summary) %>%
  mutate(SEQN = as.character(SEQN))

write_csv(summary_df, here::here("results", "nhanes_daily_summaries_actinet.csv.gz"))
