library(dplyr)
library(ggplot2)
library(paletteer)
## for manuscript 
x2 = readr::read_csv(here::here("results", "nhanes_actinet_confusion.csv.gz"))
summary2 = 
  x2 %>% 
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



p1 = summary2 %>% 
  group_by(PAXPREDM) |> 
  mutate(pct = n / sum(n)) |> 
  ungroup() |> 
  ggplot(aes(y = actinet_min, x = PAXPREDM, fill = pct * 100, label = round(pct * 100, 1))) +
  geom_tile(color = "white") + 
  geom_label(fill = "white") +
  labs(title = "Actinet vs. NHANES, column normalized",
       x = "NHANES Wear Prediction", y = "Actinet Prediction") +
  theme_minimal(base_size = 14) +
  scale_fill_viridis(option = "E") +
  theme(legend.position = "none")


p2 = summary2 %>% 
  group_by(actinet_min) |> 
  mutate(pct = n / sum(n)) |> 
  ungroup() |> 
  ggplot(aes(y = actinet_min, x = PAXPREDM, fill = pct * 100, label = round(pct * 100, 1))) +
  geom_tile(color = "white") + 
  geom_label(fill = "white") +
  labs(title = "Actinet vs. NHANES, row normalized",
       x = "NHANES Wear Prediction", y = "Actinet Prediction") +
  theme_minimal(base_size = 14) +
  scale_fill_viridis(option = "E") +
  theme(legend.position = "none")

p2
png(here::here("figures", "confusion.png"), width = 12, height = 6, units = "in", res = 350)
p1 + p2 + plot_layout(axes = "collect") + plot_annotation(tag_levels = "A")
dev.off()

### old 


x = readr::read_csv(here::here("results", "nhanes_walmsley_confusion.csv.gz"))
summary = 
  x %>% 
  group_by(actinet_min, walmsley) %>% 
  summarize(n = sum(n), .groups = "drop") %>% 
  mutate(walmsley = case_when(
    walmsley == "moderate-vigorous" ~ "mv",
    walmsley == "sedentary" ~ "sed",
    .default = walmsley
  )) 


summary %>% 
  mutate(across(-n, ~factor(.x, levels = c("sleep", "sed", "light", "mv")))) %>% 
  ggplot(aes(x = actinet_min, y = walmsley, fill = n, label = n)) + 
  geom_tile() + 
  geom_label()

summary %>% 
  mutate(across(-n, ~factor(.x, levels = c("sleep", "sed", "light", "mv")))) |> 
  group_by(walmsley) |> 
  mutate(pct = n / sum(n)) |> 
  ungroup() |> 
  ggplot(aes(y = actinet_min, x = walmsley, fill = pct, label = round(pct, 2))) +
  geom_tile() + 
  geom_label() +
  labs(title = "Actinet vs. 'our' Actinet, column normalized")

summary %>% 
  mutate(across(-n, ~factor(.x, levels = c("sleep", "sed", "light", "mv")))) |> 
  group_by(actinet_min) |> 
  mutate(pct = n / sum(n)) |> 
  ungroup() |> 
  ggplot(aes(y = actinet_min, x = walmsley, fill = pct, label = round(pct, 2))) +
  geom_tile() + 
  geom_label() + 
  labs(title = "Actinet vs. 'our' Actinet, row normalized")


x3 = readr::read_csv(here::here("results", "nhanes_walmsley_confusion_hmm.csv.gz"))
summary3 = 
  x3 %>% 
  group_by(walmsley, PAXPREDM) %>% 
  summarize(n = sum(n), .groups = "drop") %>% 
  mutate(PAXPREDM = case_when(
    PAXPREDM == 1 ~ "wake",
    PAXPREDM == 2 ~ "sleep",
    PAXPREDM == 3 ~ "nonwear",
    PAXPREDM == 4 ~ "unknown"
  )) |> 
  filter(PAXPREDM != "nonwear")



summary3 %>% 
  group_by(PAXPREDM) |> 
  mutate(pct = n / sum(n)) |> 
  ungroup() |> 
  ggplot(aes(y = walmsley, x = PAXPREDM, fill = pct, label = round(pct, 2))) +
  geom_tile() + 
  geom_label() +
  labs(title = "'Our Actinet' vs. PAXPREDM, column normalized")

summary3 %>% 
  group_by(walmsley) |> 
  mutate(pct = n / sum(n)) |> 
  ungroup() |> 
  ggplot(aes(y = walmsley, x = PAXPREDM, fill = pct, label = round(pct, 2))) +
  geom_tile() + 
  geom_label() +
  labs(title = "'Our Actinet' vs. PAXPREDM, row normalized")

x2 = readr::read_csv(here::here("results", "nhanes_actinet_confusion.csv.gz"))
summary2 = 
  x2 %>% 
  group_by(actinet_min, PAXPREDM) %>% 
  summarize(n = sum(n), .groups = "drop") %>% 
  mutate(PAXPREDM = case_when(
    PAXPREDM == 1 ~ "wake",
    PAXPREDM == 2 ~ "sleep",
    PAXPREDM == 3 ~ "nonwear",
    PAXPREDM == 4 ~ "unknown"
  )) |> 
  filter(PAXPREDM != "nonwear")


x2
summary2 %>% 
  group_by(PAXPREDM) |> 
  mutate(pct = n / sum(n)) |> 
  ungroup() |> 
  ggplot(aes(y = actinet_min, x = PAXPREDM, fill = pct, label = round(pct, 2))) +
  geom_tile() + 
  geom_label() +
  labs(title = "Actinet vs. PAXPREDM, column normalized")

summary2 %>% 
  group_by(actinet_min) |> 
  mutate(pct = n / sum(n)) |> 
  ungroup() |> 
  ggplot(aes(y = actinet_min, x = PAXPREDM, fill = pct, label = round(pct, 2))) +
  geom_tile() + 
  geom_label() +
  labs(title = "Actinet vs. PAXPREDM, row normalized")



