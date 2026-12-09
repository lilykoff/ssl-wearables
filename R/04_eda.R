library(tidyverse)
library(ggridges)
# https://ustimeuse.github.io/choropleth.html
daily = read_rds(here::here("results", "daily_df_joined.rds"))
subj = read_rds(here::here("results", "subj_df_joined.rds"))

subj |> 
  select(gender, age_cat, contains("walmsley_")) |> 
  pivot_longer(cols = -c(age_cat, gender)) |> 
  mutate(name = factor(name, levels = c("walmsley_sleep", "walmsley_sed", "walmsley_light", "walmsley_mv"))) |> 
  ggplot(aes(x = name, y = value, color = gender)) +
  geom_boxplot(position = position_dodge(), outlier.shape = NA) +
  facet_wrap(~age_cat)

subj |> 
  select(gender, age_cat, contains("walmsley_")) |> 
  pivot_longer(cols = -c(age_cat, gender)) |> 
  mutate(name = factor(name, levels = c("walmsley_sleep", "walmsley_sed", "walmsley_light", "walmsley_mv"))) |> 
  ggplot(aes(x = age_cat, y = value, color = gender)) + 
  geom_boxplot(position = position_dodge(), outlier.shape = NA) +
  facet_grid(name~ ., scales = "free_y")

subj |> 
  select(gender, age_cat, contains("walmsley_")) |> 
  pivot_longer(cols = -c(age_cat, gender)) |> 
  mutate(name = factor(name, levels = c("walmsley_sleep", "walmsley_sed", "walmsley_light", "walmsley_mv"))) |> 
  ggplot(aes(x = value, color = gender, fill = gender)) + 
  geom_density(alpha = .5) +
  facet_grid(name~age_cat, scales = "free")

subj |> 
  select(gender, age_cat, contains("willetts_")) |> 
  pivot_longer(cols = -c(age_cat, gender)) |> 
  # mutate(name = factor(name, levels = c("walmsley_sleep", "walmsley_sed", "walmsley_light", "walmsley_mv"))) |> 
  ggplot(aes(x = value, color = gender, fill = gender)) + 
  geom_density(alpha = .5) +
  facet_grid(name~age_cat, scales = "free")



subj |>
  select(contains("walmsley"), contains("willetts"), contains("steps"), contains("nhanes"), gender) |> 
  drop_na() |> 
  tbl_summary(by = gender)

subj |> 
  mutate(steps_active = steps_mv + steps_light,
         steps_mixed2 = steps_mixed + steps_walking) |> 
  select(steps_active, steps_mixed2, gender) |> 
  drop_na() |> 
  tbl_summary(by = gender)


