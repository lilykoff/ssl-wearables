## analyze preds
library(dplyr)
library(readr)
library(future)
library(furrr)
## get daily summaries 


joined_files = list.files(here::here("results", "nhanes_joined_actinet"), 
                          recursive = TRUE,
                          full.names = TRUE)



f = joined_files[1]

get_confusion = function(f) {
  # first remove flags and nonwear 
 try({
  temp = read_csv(f) %>% 
    select(SEQN, minute, PAXDAYM, PAXMTSM, PAXFLGSM, PAXPREDM, contains("steps"), 
           actinet_min) %>% 
    mutate(across(c(contains("actinet"), contains("steps"), PAXPREDM), ~if_else(!is.na(PAXFLGSM), NA, .x)),
           across(c(contains("actinet"), contains("steps")), ~if_else(PAXPREDM == 3 & !is.na(PAXPREDM), NA, .x)))  
    # mutate(actinet_min_mod = if_else(PAXPREDM == 1 & actinet_min == "sleep", "sed", actinet_min))   ## actinet modified 
  
  with(temp, table(actinet_min, PAXPREDM, PAXDAYM)) %>% 
    as_tibble() |> 
    mutate(SEQN = temp$SEQN[1])
 })
}

get_confusion(joined_files[1])
plan(multisession, workers = parallelly::availableCores() - 1)

summary_df = future_map(.x = joined_files, .f = get_confusion) 

summary_df = 
  purrr::keep(summary_df, ~is.data.frame(.x)) %>% 
  bind_rows() %>% 
  mutate(SEQN = as.character(SEQN))


write_csv(summary_df, here::here("results", "nhanes_actinet_confusion.csv.gz"))
