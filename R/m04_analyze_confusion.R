library(dplyr)
library(ggplot2)
library(paletteer)
library(patchwork)
library(viridis)
rm(list = ls())
theme_set(theme_minimal(base_size = 14))

## read in confusion data frame and filter to only days and individuals we included
conf_df = readr::read_csv(here::here("results", "nhanes_actinet_confusion.csv.gz")) |> 
  mutate(SEQN = as.character(SEQN))

valid = read_rds(here::here("results", "valid_day_key.rds"))
incl = read_rds(here::here("results", "subj_df_include.rds"))

conf_df = conf_df |> 
  right_join(valid) |> 
  filter(SEQN %in% incl$SEQN) 



summary = 
  conf_df %>% 
  group_by(actinet_min, PAXPREDM) %>% 
  summarize(n = sum(n), .groups = "drop") %>% 
  mutate(PAXPREDM = case_when(
    PAXPREDM == 1 ~ "wake",
    PAXPREDM == 2 ~ "sleep",
    PAXPREDM == 3 ~ "nonwear",
    PAXPREDM == 4 ~ "unknown"
  )) |> 
  filter(PAXPREDM != "nonwear") |> 
  mutate(actinet_min = factor(actinet_min, levels = c("sleep", "sed", "light", "mv"),
                              labels = c("Sleep", "Sedentary", "Light", "Moderate-vigorous")),
         PAXPREDM = factor(PAXPREDM, levels = c("sleep", "wake", "unknown"),
                           labels = c("Sleep", "Wake", "Unknown")))



p1 = summary %>% 
  group_by(PAXPREDM) |> 
  mutate(pct = n / sum(n),
         lab  = formatC(100 * pct, digits = 2, format = "fg", flag = "#"),
         lab = sub("\\.$", "", lab)) |> 
  ungroup() |> 
  ggplot(aes(y = actinet_min, x = PAXPREDM, fill = pct, label = lab)) +
  geom_tile(color = "white") + 
  geom_label(fill = "white") +
  labs(title = "Normalized by NHANES",
       x = "NHANES Prediction", y = "ActiNet Prediction") +
  scale_fill_viridis(option = "E") +
  theme(legend.position = "none")


p2 = summary %>% 
  group_by(actinet_min) |> 
  mutate(pct = n / sum(n),
         lab  = formatC(100 * pct, digits = 2, format = "fg", flag = "#"),
         lab = sub("\\.$", "", lab)) |> 
  ungroup() |> 
  ggplot(aes(y = actinet_min, x = PAXPREDM, fill = pct, label = lab)) +
  geom_tile(color = "white") + 
  geom_label(fill = "white") +
  labs(title = "Normalized by ActiNet",
       x = "NHANES Prediction", y = "ActiNet Prediction") +
  theme_minimal(base_size = 14) +
  scale_fill_viridis(option = "E") +
  theme(legend.position = "none")

p2

png(here::here("figures", "confusion.png"), width = 12, height = 6, units = "in", res = 350)
p1 + p2 + plot_layout(axes = "collect") + plot_annotation(tag_levels = "A")
dev.off()

