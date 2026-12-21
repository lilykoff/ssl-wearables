## analyze preds
library(dplyr)
library(readr)
library(purrr)
library(future)
library(furrr)
## get daily summaries 


walms = list.files(here::here("results", "nhanes_joined"), 
                   recursive = TRUE,
                   full.names = TRUE)

f = walms[1]

get_confusion = function(f) {
  # first remove flags and nonwear 
  try({
    temp2 = read_csv(f) |> 
      select(seqn, minute, PAXDAYM, PAXMTSM, PAXFLGSM, PAXPREDM, contains("steps"), 
             pred_hmm_walmsley, pred_hmm_willetts) %>% 
      mutate(across(c(contains("hmm"), contains("steps"), PAXPREDM), ~if_else(!is.na(PAXFLGSM), NA, .x)),
             across(c(contains("hmm"), contains("steps")), ~if_else(PAXPREDM == 3 & !is.na(PAXPREDM), NA, .x))) |> 
      select(minute, walmsley = pred_hmm_walmsley, PAXPREDM, seqn)
    
    
    
    with(temp2, table(PAXPREDM, walmsley)) %>% 
      as_tibble() |> 
      mutate(SEQN = temp2$seqn[1])
  })
  
}

plan(multisession, workers = parallelly::availableCores() - 1)
summary_df = future_map(.x = walms, .f = get_confusion) 

summary_df = 
  purrr::keep(summary_df, ~is.data.frame(.x)) %>% 
  bind_rows() %>% 
  mutate(SEQN = as.character(SEQN))

write_csv(summary_df, here::here("results", "nhanes_walmsley_confusion_hmm.csv.gz"))
