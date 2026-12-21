## analyze preds
library(dplyr)
library(readr)
library(purrr)
library(future)
library(furrr)
## get daily summaries 


acti = list.files(here::here("results", "nhanes_joined_actinet"), 
                          recursive = TRUE,
                          full.names = TRUE)



# x = read_csv(joined_files[1])
# table(x$pred_hmm_walmsley, x$pred_walmsley)
# unique(x$pred_hmm_walmsley)
# unique(x$pred_hmm_willetts)
## make 1440 
f = acti[1]

get_confusion = function(f) {
  # first remove flags and nonwear 
  try({
    wave =  sub(".*actinet\\/(.+)\\/.*", "\\1", f)
    temp = read_csv(f) %>% 
      select(SEQN, minute, PAXDAYM, PAXFLGSM, PAXPREDM, 
             actinet_min) %>% 
      mutate(across(c(contains("actinet"), contains("steps"), PAXPREDM), ~if_else(!is.na(PAXFLGSM), NA, .x)),
             across(c(contains("actinet"), contains("steps")), ~if_else(PAXPREDM == 3 & !is.na(PAXPREDM), NA, .x))) 
    
    
    temp2 = read_csv(here::here("results", "nhanes_joined", paste0(wave), paste0(temp$SEQN[1], ".csv.gz"))) |> 
      select(seqn, minute, PAXDAYM, PAXMTSM, PAXFLGSM, PAXPREDM, contains("steps"), 
             pred_hmm_walmsley, pred_hmm_willetts) %>% 
      mutate(across(c(contains("hmm"), contains("steps"), PAXPREDM), ~if_else(!is.na(PAXFLGSM), NA, .x)),
             across(c(contains("hmm"), contains("steps")), ~if_else(PAXPREDM == 3 & !is.na(PAXPREDM), NA, .x))) |> 
      select(minute, walmsley = pred_hmm_walmsley)
    
    joined = inner_join(temp |> select(minute, actinet_min), temp2, by = join_by(minute))
    
    
    with(joined, table(actinet_min, walmsley)) %>% 
      as_tibble() |> 
      mutate(SEQN = temp$SEQN[1])
  })
  
}

get_confusion(acti[1])
plan(multisession, workers = parallelly::availableCores() - 1)
summary_df = future_map(.x = acti, .f = get_confusion) 

summary_df = 
  purrr::keep(summary_df, ~is.data.frame(.x)) %>% 
  bind_rows() %>% 
  mutate(SEQN = as.character(SEQN))

write_csv(summary_df, here::here("results", "nhanes_walmsley_confusion.csv.gz"))
