## analyze preds
library(dplyr)
library(readr)
library(future)
library(furrr)
## get daily summaries 


joined_files = list.files(here::here("results", "nhanes_joined_actinet"), 
                          recursive = TRUE,
                          full.names = TRUE)



# f = joined_files[1]
f = joined_files[grepl("62163", joined_files)]

get_daily_summary = function(f) {
  # first remove flags and nonwear 
  x = 
    try({
    temp = read_csv(f) 
    
    temp |>
      mutate(lag = lag(disagree, n = 1L),
             lead = lead(disagree, n = 1L)) |>
      filter(disagree | lead | lag) |>
      select(minute, SEQN, PAXDAYM, actinet_min, disagree) |> 
      mutate(disagree_pre = if_else(disagree, lag(actinet_min, n=1L), NA),
             disagree_post = if_else(disagree, lead(actinet_min, n=1L), NA)) |> 
      filter(disagree) |> 
      select(SEQN, PAXDAYM, actinet_min, disagree_pre, disagree_post) |> 
      group_by(SEQN, PAXDAYM) |> 
      count(actinet_min, disagree_pre, disagree_post) |> 
      ungroup()
  })
  if (is.data.frame(x) && nrow(x) > 0) {
    return(x)
  } else return(NULL)
  
}

plan(multisession, workers = parallelly::availableCores() - 1)
summary_df = future_map(.x = joined_files, .f = get_daily_summary) 
plan(sequential) 

summary_df = 
  purrr::keep(summary_df, ~is.data.frame(.x)) |> 
  bind_rows() |> 
  mutate(SEQN = as.character(SEQN))

write_csv(summary_df, here::here("results", "actinet_disagree.csv.gz"))
