library(tidyverse)
library(survey)
library(viridis)
daily = read_rds(here::here("results", "daily_df_joined.rds"))
# subj = read_rds(here::here("results", "subj_df_joined.rds"))
subj = read_rds(here::here("results", "subj_df_include.rds"))

walmsley = read_csv(here::here("results", "nhanes_1440_walmsley.csv.gz"), col_types = cols(SEQN = col_character()))
willetts = read_csv(here::here("results", "nhanes_1440_willetts.csv.gz"), col_types = cols(SEQN = col_character()))

# remove NH nonwear minutes 
paxpred = read_csv(here::here("data", "nhanes_PAXPREDM.csv.xz"),
                   col_types = cols(SEQN = col_character()))


## missing IDs 
missing = 
  paxpred |> 
  dplyr::select(SEQN) |> 
  distinct() |> 
  anti_join(walmsley |> dplyr::select(SEQN) |> distinct()) 
nrow(missing) ## should be zero 

# missing |> 
#   left_join(subj, by = "SEQN")  |> 
#   dplyr::select(SEQN, data_release_cycle)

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
  inner_join(daily |> dplyr::select(SEQN, PAXDAYM), by = join_by(SEQN, PAXDAYM)) |> 
  filter(SEQN %in% subj_incl$SEQN)

walmsley_valid_svy =
  walmsley_small |> 
  inner_join(daily |> dplyr::select(SEQN, PAXDAYM, full_sample_2_year_mec_exam_weight),
             by = join_by(SEQN, PAXDAYM)) |> 
  filter(SEQN %in% subj_incl$SEQN)

summary_min = 
  walmsley_valid |> 
  pivot_longer(cols = starts_with("min")) |> 
  mutate(min = as.numeric(sub(".*min\\_", "", name))) |> 
  group_by(min, PAXDAYWM) |> 
  summarize(sleep = sum(value == "sleep", na.rm = TRUE)/sum(!is.na(value)),
            light = sum(value == "light", na.rm = TRUE)/sum(!is.na(value)),
            sed = sum(value == "sedentary", na.rm = TRUE)/sum(!is.na(value)),
            mv = sum(value == "moderate-vigorous", na.rm = TRUE)/sum(!is.na(value)),
            .groups = "drop")


summary_min_svy =
  walmsley_valid_svy |>
  rename(wt  = full_sample_2_year_mec_exam_weight ) |> 
  pivot_longer(cols = starts_with("min")) |>
  mutate(min = as.numeric(sub(".*min\\_", "", name))) |>
  group_by(min, PAXDAYWM) |>
  summarize(
    denom = sum(wt[!is.na(value)]),                       # weighted people with data at this minute
    sleep = sum(wt * (value == "sleep"),             na.rm = TRUE) / denom,
    light = sum(wt * (value == "light"),             na.rm = TRUE) / denom,
    sed   = sum(wt * (value == "sedentary"),         na.rm = TRUE) / denom,
    mv    = sum(wt * (value == "moderate-vigorous"), na.rm = TRUE) / denom,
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
            sed = sum(value == "sedentary", na.rm = TRUE)/sum(!is.na(value)),
            mv = sum(value == "moderate-vigorous", na.rm = TRUE)/sum(!is.na(value)),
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
    sed   = sum(wt * (value == "sedentary"),         na.rm = TRUE) / denom,
    mv    = sum(wt * (value == "moderate-vigorous"), na.rm = TRUE) / denom,
    .groups = "drop") |>
  dplyr::select(-denom)



summary_ov_wkday = 
  summary_min_wkday |> rename_with(.cols = -c(min, weekday), .fn = ~paste0(.x, "_raw")) |> 
  full_join(summary_min_svy_wkday |> rename_with(.cols = -c(min, weekday), .fn = ~paste0(.x, "_svywtd")),
            by = join_by(min, weekday))

write_rds(summary_ov_wkday, here::here("results", "time_use_walmsley_wkday.rds"))


### willetts 

paxpred_small = 
  paxpred |> 
  inner_join(willetts |> dplyr::select(SEQN, PAXDAYM))

willetts_small = 
  paxpred |> dplyr::select(SEQN, PAXDAYM, PAXDAYWM) |> 
  inner_join(willetts)

## check that ordering is the same 
all.equal(paxpred_small |> dplyr::select(SEQN, PAXDAYM), willetts_small |> dplyr::select(SEQN, PAXDAYM))


## make matrix w/ NA for nonwear 
wear_mat = 
  paxpred_small |> 
  mutate(across(contains("min"), ~if_else(.x == 3, NA_real_, TRUE))) |> 
  dplyr::select(starts_with("min")) |> 
  as.matrix()

# get mins from willetts 
willetts_mat = willetts_small |> 
  dplyr::select(starts_with("min")) |> 
  as.matrix()

# replace observations during nonwear with NA 
willetts_mat[is.na(wear_mat)] <- NA_character_

# rejoin w/ matrix 
willetts_small = 
  willetts_small |> 
  dplyr::select(-starts_with("min")) |> 
  bind_cols(willetts_mat)

# now remove nonvalid days 
willetts_valid =
  willetts_small |> 
  inner_join(daily |> dplyr::select(SEQN, PAXDAYM), by = join_by(SEQN, PAXDAYM)) |> 
  filter(SEQN %in% subj_incl$SEQN)

willetts_valid_svy =
  willetts_small |> 
  inner_join(daily |> dplyr::select(SEQN, PAXDAYM, full_sample_2_year_mec_exam_weight),
             by = join_by(SEQN, PAXDAYM)) |> 
  filter(SEQN %in% subj_incl$SEQN)

summary_min = 
  willetts_valid |> 
  pivot_longer(cols = starts_with("min")) |> 
  mutate(min = as.numeric(sub(".*min\\_", "", name))) |> 
  group_by(min, PAXDAYWM) |> 
  summarize(sleep = sum(value == "sleep", na.rm = TRUE)/sum(!is.na(value)),
            walk = sum(value == "walking", na.rm = TRUE)/sum(!is.na(value)),
            vehicle = sum(value == "vehicle", na.rm = TRUE)/sum(!is.na(value)),
            sitstand = sum(value == "sit-stand", na.rm = TRUE)/sum(!is.na(value)),
            other = sum(value == "mixed" | value == "bicycling", na.rm = TRUE)/sum(!is.na(value)),
            .groups = "drop")


summary_min_svy =
  willetts_valid_svy |>
  rename(wt  = full_sample_2_year_mec_exam_weight ) |> 
  pivot_longer(cols = starts_with("min")) |>
  mutate(min = as.numeric(sub(".*min\\_", "", name))) |>
  group_by(min, PAXDAYWM) |>
  summarize(
    denom = sum(wt[!is.na(value)]),                       # weighted people with data at this minute
    sleep = sum(wt * (value == "sleep"),             na.rm = TRUE) / denom,
    walk = sum(wt * (value == "walking"),             na.rm = TRUE) / denom,
    vehicle   = sum(wt * (value == "vehicle"),         na.rm = TRUE) / denom,
    sitstand    = sum(wt * (value == "sit-stand"), na.rm = TRUE) / denom,
    other    = sum(wt * (value %in% c("mixed", "bicycling")), na.rm = TRUE) / denom,
    .groups = "drop") |>
  dplyr::select(-denom)


summary_ov = 
  summary_min |> rename_with(.cols = -c(min, PAXDAYWM), .fn = ~paste0(.x, "_raw")) |> 
  full_join(summary_min_svy |> rename_with(.cols = -c(min, PAXDAYWM), .fn = ~paste0(.x, "_svywtd")),
            by = join_by(min, PAXDAYWM))

write_rds(summary_ov, here::here("results", "time_use_willetts.rds"))

### make weekday/weekend 
summary_min_wkday = 
  willetts_valid |> 
  pivot_longer(cols = starts_with("min")) |> 
  mutate(min = as.numeric(sub(".*min\\_", "", name)),
         weekday = PAXDAYWM %in% c(2:6)) |> 
  group_by(min, weekday) |> 
  summarize(sleep = sum(value == "sleep", na.rm = TRUE)/sum(!is.na(value)),
            walk = sum(value == "walking", na.rm = TRUE)/sum(!is.na(value)),
            vehicle = sum(value == "vehicle", na.rm = TRUE)/sum(!is.na(value)),
            sitstand = sum(value == "sit-stand", na.rm = TRUE)/sum(!is.na(value)),
            other = sum(value == "mixed" | value == "bicycling", na.rm = TRUE)/sum(!is.na(value)),
            .groups = "drop")


summary_min_svy_wkday =
  willetts_valid_svy |>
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
    walk = sum(wt * (value == "walking"),             na.rm = TRUE) / denom,
    vehicle   = sum(wt * (value == "vehicle"),         na.rm = TRUE) / denom,
    sitstand    = sum(wt * (value == "sit-stand"), na.rm = TRUE) / denom,
    other    = sum(wt * (value %in% c("mixed", "bicycling")), na.rm = TRUE) / denom,
    .groups = "drop") |>
  dplyr::select(-denom)



summary_ov_wkday = 
  summary_min_wkday |> rename_with(.cols = -c(min, weekday), .fn = ~paste0(.x, "_raw")) |> 
  full_join(summary_min_svy_wkday |> rename_with(.cols = -c(min, weekday), .fn = ~paste0(.x, "_svywtd")),
            by = join_by(min, weekday))

write_rds(summary_ov_wkday, here::here("results", "time_use_willetts_wkday.rds"))




