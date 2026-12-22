library(tidyverse)
library(survey)
library(viridis)
force1 = force3 = FALSE 
force2 = TRUE
daily = read_rds(here::here("results", "daily_df_joined.rds"))
subj = read_rds(here::here("results", "subj_df_include.rds"))
day_key = read_rds(here::here("results", "valid_day_key.rds"))


out1 = c(here::here("results", "time_use_walmsley.rds"),
        here::here("results", "time_use_walmsley_wkday.rds"))

if(!all(file.exists(out1)) || force1) {
  walmsley = read_csv(here::here("results", "nhanes_1440_actinet.csv.gz"), col_types = cols(SEQN = col_character()))
  
  # remove NH nonwear minutes 
  paxpred = read_csv(here::here("data", "nhanes_PAXPREDM.csv.xz"),
                     col_types = cols(SEQN = col_character()))
  
  ## make sure same order for paxpred and walmsley 
  paxpred_small = 
    paxpred |> 
    inner_join(walmsley |> dplyr::select(SEQN, PAXDAYM))
  
  walmsley_small = 
    paxpred |> dplyr::select(SEQN, PAXDAYM, PAXDAYWM) |> 
    inner_join(walmsley)
  
  ## check that ordering is the same 
  all.equal(paxpred_small |> dplyr::select(SEQN, PAXDAYM), walmsley_small |> dplyr::select(SEQN, PAXDAYM))
  
  
  ## make matrix w/ NA for nonwear 
  wear_mat = 
    paxpred_small |> 
    mutate(across(contains("min"), ~if_else(.x == 3, NA_real_, TRUE))) |> 
    dplyr::select(starts_with("min")) |> 
    as.matrix()
  
  # get mins from walmsley 
  walmsley_mat = walmsley_small |> 
    dplyr::select(starts_with("min")) |> 
    as.matrix()
  
  # replace observations during nonwear with NA 
  walmsley_mat[is.na(wear_mat)] <- NA_character_
  
  # rejoin w/ matrix 
  walmsley_small = 
    walmsley_small |> 
    dplyr::select(-starts_with("min")) |> 
    bind_cols(walmsley_mat)
  
  # now remove nonvalid days 
  
  walmsley_valid =
    walmsley_small |> 
    inner_join(day_key, by = join_by(SEQN, PAXDAYM)) |>  # include days 
    filter(SEQN %in% subj$SEQN) # include subjects
  
  walmsley_valid_svy =
    walmsley_small |> 
    inner_join(daily |> dplyr::select(SEQN, PAXDAYM, full_sample_2_year_mec_exam_weight),
               by = join_by(SEQN, PAXDAYM)) |> 
    filter(SEQN %in% subj$SEQN)
  
  summary_min = 
    walmsley_valid |> 
    pivot_longer(cols = starts_with("min")) |> 
    mutate(min = as.numeric(sub(".*min\\_", "", name))) |> 
    group_by(min, PAXDAYWM) |> 
    summarize(sleep = sum(value == "sleep", na.rm = TRUE)/sum(!is.na(value)),
              light = sum(value == "light", na.rm = TRUE)/sum(!is.na(value)),
              sed = sum(value == "sed", na.rm = TRUE)/sum(!is.na(value)),
              mv = sum(value == "mv", na.rm = TRUE)/sum(!is.na(value)),
              .groups = "drop")
  
  
  summary_min_svy =
    walmsley_valid_svy |>
    rename(wt  = full_sample_2_year_mec_exam_weight ) |> # don't need to turn into 4 year weights because we renormalize below 
    pivot_longer(cols = starts_with("min")) |>
    mutate(min = as.numeric(sub(".*min\\_", "", name))) |>
    group_by(min, PAXDAYWM) |>
    summarize(
      denom = sum(wt[!is.na(value)]),                       # weighted people with data at this minute
      sleep = sum(wt * (value == "sleep"),             na.rm = TRUE) / denom,
      light = sum(wt * (value == "light"),             na.rm = TRUE) / denom,
      sed   = sum(wt * (value == "sed"),         na.rm = TRUE) / denom,
      mv    = sum(wt * (value == "mv"), na.rm = TRUE) / denom,
      .groups = "drop") |>
    dplyr::select(-denom)
  
  
  summary_ov = 
    summary_min |> rename_with(.cols = -c(min, PAXDAYWM), .fn = ~paste0(.x, "_raw")) |> 
    full_join(summary_min_svy |> rename_with(.cols = -c(min, PAXDAYWM), .fn = ~paste0(.x, "_svywtd")),
              by = join_by(min, PAXDAYWM))
  
  write_rds(summary_ov, here::here("results", "time_use_walmsley.rds"))
  
  ### make weekday/weekend 
  summary_min_wkday = 
    walmsley_valid |> 
    pivot_longer(cols = starts_with("min")) |> 
    mutate(min = as.numeric(sub(".*min\\_", "", name)),
           weekday = PAXDAYWM %in% c(2:6)) |> 
    group_by(min, weekday) |> 
    summarize(sleep = sum(value == "sleep", na.rm = TRUE)/sum(!is.na(value)),
              light = sum(value == "light", na.rm = TRUE)/sum(!is.na(value)),
              sed = sum(value == "sed", na.rm = TRUE)/sum(!is.na(value)),
              mv = sum(value == "mv", na.rm = TRUE)/sum(!is.na(value)),
              .groups = "drop")
  
  
  summary_min_svy_wkday =
    walmsley_valid_svy |>
    rename(wt  = full_sample_2_year_mec_exam_weight ) |> 
    mutate(weekday = PAXDAYWM %in% c(2:6)) |> 
    group_by(SEQN, weekday) |> 
    mutate(n_valid_days = n()) |> 
    ungroup() |> 
    mutate(wt = wt / n_valid_days) |> 
    pivot_longer(cols = starts_with("min")) |>
    mutate(min = as.numeric(sub(".*min\\_", "", name))) |>
    group_by(min, weekday) |>
    summarize(
      denom = sum(wt[!is.na(value)]),                       # weighted people with data at this minute
      sleep = sum(wt * (value == "sleep"),             na.rm = TRUE) / denom,
      light = sum(wt * (value == "light"),             na.rm = TRUE) / denom,
      sed   = sum(wt * (value == "sed"),         na.rm = TRUE) / denom,
      mv    = sum(wt * (value == "mv"), na.rm = TRUE) / denom,
      .groups = "drop") |>
    dplyr::select(-denom)
  
  
  
  summary_ov_wkday = 
    summary_min_wkday |> rename_with(.cols = -c(min, weekday), .fn = ~paste0(.x, "_raw")) |> 
    full_join(summary_min_svy_wkday |> rename_with(.cols = -c(min, weekday), .fn = ~paste0(.x, "_svywtd")),
              by = join_by(min, weekday))
  
  write_rds(summary_ov_wkday, here::here("results", "time_use_walmsley_wkday.rds"))
}


#### repeat, sensitivity analysis 
out2 = c(here::here("results", "time_use_walmsley_sens.rds"),
        here::here("results", "time_use_walmsley_wkday_sens.rds"))

if(!all(file.exists(out2)) || force2) {
  daily = read_rds(here::here("results", "daily_df_joined_sens.rds"))
  
  subj = read_rds(here::here("results", "subj_df_include_sens.rds"))
  walmsley = read_csv(here::here("results", "nhanes_1440_actinet_v3.csv.gz"), col_types = cols(SEQN = col_character()))
  
  paxpred = read_csv(here::here("data", "nhanes_PAXPREDM.csv.xz"),
                     col_types = cols(SEQN = col_character()))
  ## make sure same order for paxpred and walmsley 
  paxpred_small = 
    paxpred |> 
    inner_join(walmsley |> dplyr::select(SEQN, PAXDAYM))
  
  walmsley_small = 
    paxpred |> dplyr::select(SEQN, PAXDAYM, PAXDAYWM) |> 
    inner_join(walmsley)
  
  ## check that ordering is the same 
  all.equal(paxpred_small |> dplyr::select(SEQN, PAXDAYM), walmsley_small |> dplyr::select(SEQN, PAXDAYM))
  
  
  ## make matrix w/ NA for nonwear 
  wear_mat = 
    paxpred_small |> 
    mutate(across(contains("min"), ~if_else(.x == 3, NA_real_, TRUE))) |> 
    dplyr::select(starts_with("min")) |> 
    as.matrix()
  
  # get mins from walmsley 
  walmsley_mat = walmsley_small |> 
    dplyr::select(starts_with("min")) |> 
    as.matrix()
  
  # replace observations during nonwear with NA 
  walmsley_mat[is.na(wear_mat)] <- NA_character_
  
  # rejoin w/ matrix 
  walmsley_small = 
    walmsley_small |> 
    dplyr::select(-starts_with("min")) |> 
    bind_cols(walmsley_mat)
  
  # now remove nonvalid days 
  
  walmsley_valid =
    walmsley_small |> 
    inner_join(valid_key, by = join_by(SEQN, PAXDAYM)) |> 
    filter(SEQN %in% subj$SEQN)
  
  walmsley_valid_svy =
    walmsley_small |> 
    inner_join(daily |> dplyr::select(SEQN, PAXDAYM, full_sample_2_year_mec_exam_weight),
               by = join_by(SEQN, PAXDAYM)) |> 
    filter(SEQN %in% subj$SEQN)
  
  summary_min = 
    walmsley_valid |> 
    pivot_longer(cols = starts_with("min")) |> 
    mutate(min = as.numeric(sub(".*min\\_", "", name))) |> 
    group_by(min, PAXDAYWM) |> 
    summarize(sleep = sum(value == "sleep", na.rm = TRUE)/sum(!is.na(value)),
              light = sum(value == "light", na.rm = TRUE)/sum(!is.na(value)),
              sed = sum(value == "sed", na.rm = TRUE)/sum(!is.na(value)),
              mv = sum(value == "mv", na.rm = TRUE)/sum(!is.na(value)),
              .groups = "drop")
  
  
  summary_min_svy =
    walmsley_valid_svy |>
    rename(wt  = full_sample_2_year_mec_exam_weight ) |> # don't need to turn into 4 year weights because we renormalize below 
    pivot_longer(cols = starts_with("min")) |>
    mutate(min = as.numeric(sub(".*min\\_", "", name))) |>
    group_by(min, PAXDAYWM) |>
    summarize(
      denom = sum(wt[!is.na(value)]),                       # weighted people with data at this minute
      sleep = sum(wt * (value == "sleep"),             na.rm = TRUE) / denom,
      light = sum(wt * (value == "light"),             na.rm = TRUE) / denom,
      sed   = sum(wt * (value == "sed"),         na.rm = TRUE) / denom,
      mv    = sum(wt * (value == "mv"), na.rm = TRUE) / denom,
      .groups = "drop") |>
    dplyr::select(-denom)
  
  
  summary_ov = 
    summary_min |> rename_with(.cols = -c(min, PAXDAYWM), .fn = ~paste0(.x, "_raw")) |> 
    full_join(summary_min_svy |> rename_with(.cols = -c(min, PAXDAYWM), .fn = ~paste0(.x, "_svywtd")),
              by = join_by(min, PAXDAYWM))
  
  write_rds(summary_ov, here::here("results", "time_use_walmsley_sens.rds"))
  
  ### make weekday/weekend 
  summary_min_wkday = 
    walmsley_valid |> 
    pivot_longer(cols = starts_with("min")) |> 
    mutate(min = as.numeric(sub(".*min\\_", "", name)),
           weekday = PAXDAYWM %in% c(2:6)) |> 
    group_by(min, weekday) |> 
    summarize(sleep = sum(value == "sleep", na.rm = TRUE)/sum(!is.na(value)),
              light = sum(value == "light", na.rm = TRUE)/sum(!is.na(value)),
              sed = sum(value == "sed", na.rm = TRUE)/sum(!is.na(value)),
              mv = sum(value == "mv", na.rm = TRUE)/sum(!is.na(value)),
              .groups = "drop")
  
  
  summary_min_svy_wkday =
    walmsley_valid_svy |>
    rename(wt  = full_sample_2_year_mec_exam_weight ) |> 
    mutate(weekday = PAXDAYWM %in% c(2:6)) |> 
    group_by(SEQN, weekday) |> 
    mutate(n_valid_days = n()) |> 
    ungroup() |> 
    mutate(wt = wt / n_valid_days) |> 
    pivot_longer(cols = starts_with("min")) |>
    mutate(min = as.numeric(sub(".*min\\_", "", name))) |>
    group_by(min, weekday) |>
    summarize(
      denom = sum(wt[!is.na(value)]),                       # weighted people with data at this minute
      sleep = sum(wt * (value == "sleep"),             na.rm = TRUE) / denom,
      light = sum(wt * (value == "light"),             na.rm = TRUE) / denom,
      sed   = sum(wt * (value == "sed"),         na.rm = TRUE) / denom,
      mv    = sum(wt * (value == "mv"), na.rm = TRUE) / denom,
      .groups = "drop") |>
    dplyr::select(-denom)
  
  
  
  summary_ov_wkday = 
    summary_min_wkday |> rename_with(.cols = -c(min, weekday), .fn = ~paste0(.x, "_raw")) |> 
    full_join(summary_min_svy_wkday |> rename_with(.cols = -c(min, weekday), .fn = ~paste0(.x, "_svywtd")),
              by = join_by(min, weekday))
  
  write_rds(summary_ov_wkday, here::here("results", "time_use_walmsley_wkday_sens.rds"))
  
  
}


## make for PAXPREDM
out3 = c(here::here("results", "time_use_paxpred.rds"),
        here::here("results", "time_use_paxpred_wkday.rds"))

if(!all(file.exists(out3)) || force3){ 
  paxpred = read_csv(here::here("data", "nhanes_PAXPREDM.csv.xz"),
                     col_types = cols(SEQN = col_character()))
  
  
  paxpred_valid =
    paxpred |> 
    inner_join(day_key, by = join_by(SEQN, PAXDAYM)) |>  # include days 
    filter(SEQN %in% subj$SEQN) # include subjects
  
  paxpred_valid_svy =
    paxpred_valid |> 
    inner_join(daily |> dplyr::select(SEQN, PAXDAYM, full_sample_2_year_mec_exam_weight),
               by = join_by(SEQN, PAXDAYM)) |> 
    filter(SEQN %in% subj$SEQN)
  
  summary_min = 
    paxpred_valid |> 
    pivot_longer(cols = starts_with("min")) |> 
    mutate(min = as.numeric(sub(".*min\\_", "", name))) |> 
    group_by(min, PAXDAYWM) |> 
    summarize(wake = sum(value == 1, na.rm = TRUE)/sum(!is.na(value)),
              sleep = sum(value == 2, na.rm = TRUE)/sum(!is.na(value)),
              nonwear = sum(value == 3, na.rm = TRUE)/sum(!is.na(value)),
              unkonwn = sum(value == 4, na.rm = TRUE)/sum(!is.na(value)),
              .groups = "drop")
  
  
  summary_min_svy =
    paxpred_valid_svy |>
    rename(wt  = full_sample_2_year_mec_exam_weight ) |> # don't need to turn into 4 year weights because we renormalize below 
    pivot_longer(cols = starts_with("min")) |>
    mutate(min = as.numeric(sub(".*min\\_", "", name))) |>
    group_by(min, PAXDAYWM) |>
    summarize(
      denom = sum(wt[!is.na(value)]),                       # weighted people with data at this minute
      wake = sum(wt * (value == 1),             na.rm = TRUE) / denom,
      sleep = sum(wt * (value == 2),             na.rm = TRUE) / denom,
      nonwear   = sum(wt * (value == 3),         na.rm = TRUE) / denom,
      unknown    = sum(wt * (value == 4), na.rm = TRUE) / denom,
      .groups = "drop") |>
    dplyr::select(-denom)
  
  
  summary_ov = 
    summary_min |> rename_with(.cols = -c(min, PAXDAYWM), .fn = ~paste0(.x, "_raw")) |> 
    full_join(summary_min_svy |> rename_with(.cols = -c(min, PAXDAYWM), .fn = ~paste0(.x, "_svywtd")),
              by = join_by(min, PAXDAYWM))
  
  write_rds(summary_ov, here::here("results", "time_use_paxpred.rds"))
  
  ### make weekday/weekend 
  summary_min_wkday = 
    paxpred_valid |> 
    pivot_longer(cols = starts_with("min")) |> 
    mutate(min = as.numeric(sub(".*min\\_", "", name)),
           weekday = PAXDAYWM %in% c(2:6)) |> 
    group_by(min, weekday) |> 
    summarize(wake = sum(value == 1, na.rm = TRUE)/sum(!is.na(value)),
              sleep = sum(value == 2, na.rm = TRUE)/sum(!is.na(value)),
              nonwear = sum(value == 3, na.rm = TRUE)/sum(!is.na(value)),
              unkonwn = sum(value == 4, na.rm = TRUE)/sum(!is.na(value)),
              .groups = "drop")
  
  
  summary_min_svy_wkday =
    paxpred_valid_svy |>
    rename(wt  = full_sample_2_year_mec_exam_weight ) |> 
    mutate(weekday = PAXDAYWM %in% c(2:6)) |> 
    group_by(SEQN, weekday) |> 
    mutate(n_valid_days = n()) |> 
    ungroup() |> 
    mutate(wt = wt / n_valid_days) |> 
    pivot_longer(cols = starts_with("min")) |>
    mutate(min = as.numeric(sub(".*min\\_", "", name))) |>
    group_by(min, weekday) |>
    summarize(
      denom = sum(wt[!is.na(value)]),                       # weighted people with data at this minute
      wake = sum(wt * (value == 1),             na.rm = TRUE) / denom,
      sleep = sum(wt * (value == 2),             na.rm = TRUE) / denom,
      nonwear   = sum(wt * (value == 3),         na.rm = TRUE) / denom,
      unknown    = sum(wt * (value == 4), na.rm = TRUE) / denom,
      .groups = "drop") |>
    dplyr::select(-denom)
  
  
  
  summary_ov_wkday = 
    summary_min_wkday |> rename_with(.cols = -c(min, weekday), .fn = ~paste0(.x, "_raw")) |> 
    full_join(summary_min_svy_wkday |> rename_with(.cols = -c(min, weekday), .fn = ~paste0(.x, "_svywtd")),
              by = join_by(min, weekday))
  
  write_rds(summary_ov_wkday, here::here("results", "time_use_paxpred_wkday.rds"))
  
}
