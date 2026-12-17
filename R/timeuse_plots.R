## time use plots 
library(paletteer)
library(tidyverse)
will_wday = read_rds(here::here("results", "time_use_willetts_wkday.rds"))
walm_wday = read_rds(here::here("results", "time_use_walmsley_wkday.rds"))

will = read_rds(here::here("results", "time_use_willetts.rds"))
walm = read_rds(here::here("results", "time_use_walmsley.rds"))


# heatmaps 
for(var in colnames(walm |> dplyr::select(contains("svywtd")))) {
  p = walm |> 
    rename(v = all_of(var)) |> 
    mutate(PAXDAYWM = factor(PAXDAYWM, levels = c(2, 3, 4, 5, 6, 7, 1),
                             labels = c("Mon", "Tue", "Weds", "Thu", "Fri", "Sat", "Sun"))) |> 
    ggplot(aes(x = min, y = PAXDAYWM, fill = v)) +
    geom_tile(color = NA) +
    scale_fill_viridis_c(option = "C", labels = scales::percent, name = "Share of people") +
    labs(title = paste0(var)) +
    geom_hline(data = tibble(PAXDAYWM = seq(1:7)),
               aes(yintercept = PAXDAYWM + .5)) +
    theme_minimal() +
    theme(panel.grid = element_blank()) +
    scale_x_continuous(breaks = seq(0, 1440, 60), labels = seq(0, 24, 1), limits = c(0, 1440), expand = c(0, 0),
                       name = "Hour of Day")
  print(p)
}

for(var in colnames(will |> dplyr::select(contains("svywtd")))) {
  p = will |> 
    rename(v = all_of(var)) |> 
    mutate(PAXDAYWM = factor(PAXDAYWM, levels = c(2, 3, 4, 5, 6, 7, 1),
                             labels = c("Mon", "Tue", "Weds", "Thu", "Fri", "Sat", "Sun"))) |> 
    ggplot(aes(x = min, y = PAXDAYWM, fill = v)) +
    geom_tile(color = NA) +
    scale_fill_viridis_c(option = "C", labels = scales::percent, name = "Share of people") +
    labs(title = paste0(var)) +
    geom_hline(data = tibble(PAXDAYWM = seq(1:7)),
               aes(yintercept = PAXDAYWM + .5)) +
    theme_minimal() +
    theme(panel.grid = element_blank()) +
    scale_x_continuous(breaks = seq(0, 1440, 60), labels = seq(0, 24, 1), limits = c(0, 1440), expand = c(0, 0),
                       name = "Hour of Day")
  print(p)
}

## lasagna
paletteer_d("colorBlindness::Blue2DarkRed12Steps")



walm_wday |> 
  mutate(wday = if_else(weekday, "Weekday", "Weekend")) |> 
  pivot_longer(cols = contains("svy")) |> 
  mutate(name = factor(name, levels = c("sleep_svywtd", "light_svywtd", "sed_svywtd", "mv_svywtd"),
                       labels = c("Sleep", "Sedentary", "Light", "Moderate-vigorous"))) |> 
  ggplot(aes(x = min, y = value, fill = name)) +
  geom_col(width = 1, position = position_stack(reverse = TRUE), colour = NA) +
  scale_x_continuous(breaks = seq(0, 1440, 60), labels = seq(0, 24, 1), limits = c(0, 1440), expand = c(0, 0)) +
  scale_y_continuous(labels = scales::percent, expand = c(0, 0)) +
  labs(x = "Hour of day", y = "Share of time") +
  theme_minimal() +
  theme(panel.grid = element_blank(), legend.position = "bottom") +
  facet_wrap(.~wday) + 
  scale_fill_manual(values = c("#290AD8FF", "#3FA0FFFF", "#FFAD72FF", "#A50021FF"),
                    name = "Walmsley Category") 
  # scale_fill_paletteer_d("ggthemes::colorblind", direction = -1, name = "Walmsley Category")

will_wday |> 
  mutate(wday = if_else(weekday, "Weekday", "Weekend")) |> 
  pivot_longer(cols = contains("svy")) |> 
  mutate(name = factor(name, levels = c("sleep_svywtd", "sitstand_svywtd", "vehicle_svywtd", "walk_svywtd", "other_svywtd"),
                       labels = c("Sleep", "Sit/stand", "Vehicle", "Walk", "Other"))) |> 
  ggplot(aes(x = min, y = value, fill = name)) +
  geom_col(width = 1, position = position_stack(reverse = TRUE), colour = NA) +
  scale_x_continuous(breaks = seq(0, 1440, 60), labels = seq(0, 24, 1), limits = c(0, 1440), expand = c(0, 0)) +
  scale_y_continuous(labels = scales::percent, expand = c(0, 0)) +
  labs(x = "Hour of day", y = "Share of time") +
  theme_minimal() +
  theme(panel.grid = element_blank(), legend.position = "bottom") +
  facet_wrap(.~wday) + 
  scale_fill_manual(values = c("#290AD8FF", "#3FA0FFFF", "#72D9FFFF", "#F76D5EFF", "#FFE099FF"),
                    name = "Walmsley Category") 
  # scale_fill_paletteer_d("ggthemes::colorblind", direction = -1, name = "Willetts Category")



  