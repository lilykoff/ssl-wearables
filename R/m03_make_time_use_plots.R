## time use plots 
library(paletteer)
library(tidyverse)
library(patchwork)
rm(list = ls())

theme_set(theme_minimal(base_size = 14))
## read in data 
walm_wday = read_rds(here::here("results", "time_use_walmsley_wkday.rds"))
walm = read_rds(here::here("results", "time_use_walmsley.rds"))

walm_wday_mod = read_rds(here::here("results", "time_use_walmsley_wkday_mod.rds"))
walm_mod = read_rds(here::here("results", "time_use_walmsley_mod.rds"))

paxpred_wday = read_rds(here::here("results", "time_use_paxpred_wkday.rds"))
paxpred = read_rds(here::here("results", "time_use_paxpred.rds"))

##########
# heatmaps
#########

sleep_mod = walm_mod |> 
  mutate(PAXDAYWM = factor(PAXDAYWM, levels = c(2, 3, 4, 5, 6, 7, 1),
                           labels = c("Mon", "Tue", "Weds", "Thu", "Fri", "Sat", "Sun"))) |> 
  ggplot(aes(x = min, y = PAXDAYWM, fill = sleep_svywtd)) +
  geom_tile(color = NA) +
  scale_fill_viridis_c(option = "C", labels = scales::percent, name = "Share of people",
                       limits = c(0, 1)) +
  labs(title = "Sleep", y = "Day of Week") +
  geom_hline(data = tibble(PAXDAYWM = seq(1:7)),
             aes(yintercept = PAXDAYWM + .5)) +
  theme(panel.grid = element_blank()) +
  scale_x_continuous(breaks = seq(0, 1440, 120), labels = seq(0, 24, 2), limits = c(0, 1440), expand = c(0, 0),
                     name = "Hour of Day")
sleep_mod

light = walm |> 
  mutate(PAXDAYWM = factor(PAXDAYWM, levels = c(2, 3, 4, 5, 6, 7, 1),
                           labels = c("Mon", "Tue", "Weds", "Thu", "Fri", "Sat", "Sun"))) |> 
  ggplot(aes(x = min, y = PAXDAYWM, fill = light_svywtd)) +
  geom_tile(color = NA) +
  scale_fill_viridis_c(option = "C", labels = scales::percent, name = "Share of people",
                       limits = c(0, .45)) +
  labs(title = "Light Physical Activity", y = "Day of Week") +
  geom_hline(data = tibble(PAXDAYWM = seq(1:7)),
             aes(yintercept = PAXDAYWM + .5)) +
  theme(panel.grid = element_blank()) +
  scale_x_continuous(breaks = seq(0, 1440, 120), labels = seq(0, 24, 2), limits = c(0, 1440), expand = c(0, 0),
                     name = "Hour of Day")
light

sed_mod = walm_mod |> 
  mutate(PAXDAYWM = factor(PAXDAYWM, levels = c(2, 3, 4, 5, 6, 7, 1),
                           labels = c("Mon", "Tue", "Weds", "Thu", "Fri", "Sat", "Sun"))) |> 
  ggplot(aes(x = min, y = PAXDAYWM, fill = sed_svywtd)) +
  geom_tile(color = NA) +
  scale_fill_viridis_c(option = "C", labels = scales::percent, name = "Share of people",
                       limits = c(0, .7)) +
  labs(title = "Sedentary", y = "Day of Week") +
  geom_hline(data = tibble(PAXDAYWM = seq(1:7)),
             aes(yintercept = PAXDAYWM + .5)) +
  theme(panel.grid = element_blank()) +
  scale_x_continuous(breaks = seq(0, 1440, 120), labels = seq(0, 24, 2), limits = c(0, 1440), expand = c(0, 0),
                     name = "Hour of Day")
sed_mod


mvpa = walm |> 
  mutate(PAXDAYWM = factor(PAXDAYWM, levels = c(2, 3, 4, 5, 6, 7, 1),
                           labels = c("Mon", "Tue", "Weds", "Thu", "Fri", "Sat", "Sun"))) |> 
  ggplot(aes(x = min, y = PAXDAYWM, fill = mv_svywtd)) +
  geom_tile(color = NA) +
  scale_fill_viridis_c(option = "C", labels = scales::percent, name = "Share of people",
                       limits = c(0, .09)) +
  labs(title = "Moderate-vigorous physical activity", y = "Day of Week") +
  geom_hline(data = tibble(PAXDAYWM = seq(1:7)),
             aes(yintercept = PAXDAYWM + .5)) +
  theme_minimal(base_size=14) +
  theme(panel.grid = element_blank()) +
  scale_x_continuous(breaks = seq(0, 1440, 120), labels = seq(0, 24, 2), limits = c(0, 1440), expand = c(0, 0),
                     name = "Hour of Day")

mvpa

png(here::here("figures", "timeuse_heatmap.png"), width = 12, height = 8, units = "in", res = 350)
sleep_mod + sed_mod + light + mvpa + plot_layout(axes = "collect")
dev.off()


##########
# lasagna plots
#########


walm_p = 
  walm_wday |> 
  mutate(wday = if_else(weekday, "Weekday", "Weekend")) |> 
  pivot_longer(cols = contains("svy")) |> 
  mutate(name = factor(name, levels = c("sleep_svywtd", "sed_svywtd", "light_svywtd", "mv_svywtd"),
                       labels = c("Sleep", "Sedentary", "Light", "Moderate-vigorous"))) |> 
  ggplot(aes(x = min, y = value, fill = name)) +
  geom_col(width = 1, position = position_stack(reverse = TRUE), colour = NA) +
  scale_x_continuous(breaks = seq(240, 1440, 240), labels = seq(4, 24, 4), limits = c(0, 1440), expand = c(0, 0)) +
  scale_y_continuous(labels = scales::percent, expand = c(0, 0), breaks =seq(0, 1, .1)) +
  labs(x = "Hour of day", y = "Share of time", title ="ActiNet Original") +
  theme(panel.grid = element_blank(), legend.position = "bottom") +
  facet_wrap(.~wday) + 
  scale_fill_manual(values = c("#290AD8FF", "#3FA0FFFF", "#FFAD72FF", "#A50021FF"),
                    name = "Activity Prediction") 


walm_p_mod = 
  walm_wday_mod |> 
  mutate(wday = if_else(weekday, "Weekday", "Weekend")) |> 
  pivot_longer(cols = contains("svy")) |> 
  mutate(name = factor(name, levels = c("sleep_svywtd", "sed_svywtd", "light_svywtd", "mv_svywtd"),
                       labels = c("Sleep", "Sedentary", "Light", "Moderate-vigorous"))) |> 
  ggplot(aes(x = min, y = value, fill = name)) +
  geom_col(width = 1, position = position_stack(reverse = TRUE), colour = NA) +
  scale_x_continuous(breaks = seq(240, 1440, 240), labels = seq(4, 24, 4), limits = c(0, 1440), expand = c(0, 0)) +
  scale_y_continuous(labels = scales::percent, expand = c(0, 0), breaks =seq(0, 1, .1)) +
  labs(x = "Hour of day", y = "Share of time", title ="ActiNet Modified") +
  theme(panel.grid = element_blank(), legend.position = "bottom") +
  facet_wrap(.~wday) + 
  scale_fill_manual(values = c("#290AD8FF", "#3FA0FFFF", "#FFAD72FF", "#A50021FF"),
                    name = "Activity Prediction") 


png(here::here("figures", "timeuse_lasagna.png"), width = 12, height = 6, units = "in", res = 350)
walm_p_mod + walm_p + plot_layout(axes = "collect", guides = "collect") + plot_annotation(tag_levels = "A") &
  theme(legend.position = "bottom")
dev.off()

## numbers for manuscript
walm_wday_mod |> 
  filter(weekday) |> 
  filter(sleep_svywtd < .5)

walm_wday_mod |> 
  filter(weekday) |> 
  arrange(desc(sleep_svywtd)) |> 
  mutate(hr = min / 60)

walm_wday_mod |> 
  filter(weekday) |> 
  filter(sleep_svywtd < .5)

## as a check -- paxpred lasagna 
paxpred_wday |> 
  mutate(wday = if_else(weekday, "Weekday", "Weekend")) |> 
  pivot_longer(cols = contains("svy")) |> 
  mutate(name = factor(name, levels = c("sleep_svywtd", "wake_svywtd", "nonwear_svywtd", "unknown_svywtd"),
                       labels = c("Sleep", "Wake", "Nonwear", "Unknown"))) |> 
  ggplot(aes(x = min, y = value, fill = name)) +
  geom_col(width = 1, position = position_stack(reverse = TRUE), colour = NA) +
  scale_x_continuous(breaks = seq(0, 1440, 120), labels = seq(0, 24, 2), limits = c(0, 1440), expand = c(0, 0)) +
  scale_y_continuous(labels = scales::percent, expand = c(0, 0), breaks = seq(0, 1, .1)) +
  labs(x = "Hour of day", y = "Share of time", title ="Time Use, PAXPRED Categories") +
  theme(panel.grid = element_blank(), legend.position = "bottom") +
  facet_wrap(.~wday) + 
  scale_fill_manual(values = c("#290AD8FF", "#3FA0FFFF", "#FFAD72FF", "#A50021FF"),
                    name = "PAXPREDM") 



