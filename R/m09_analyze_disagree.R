## analyze disagree
library(tidyverse)
library(geomtextpath)
library(viridis)
valid = read_rds(here::here("results", "valid_day_key.rds"))
incl = read_rds(here::here("results", "subj_df_include.rds"))

disagree = read_csv(here::here("results", "actinet_disagree.csv.gz"),
                    col_types = cols(SEQN = col_character()))
disagree = 
  disagree |> 
  right_join(valid) |> 
  filter(SEQN %in% incl$SEQN)

summarized = 
  disagree |> 
  group_by(SEQN, PAXDAYM) |> 
  summarize(n = sum(n)) |> 
  ungroup() |> 
  right_join(valid, by = join_by(SEQN, PAXDAYM)) |> 
  mutate(n = if_else(is.na(n), 0, n))

mean(summarized$n)
mean(summarized$n)/1440 * 100
summarized |> 
  ggplot(aes(x = n)) +
  geom_histogram(color = "black") +
  labs(x = "Number of Disagree Minutes per Day", y = "Count") +
  scale_x_continuous(breaks = seq(0, 80, 10)) +
  geom_labelvline(aes(xintercept = median(summarized$n)), label = paste0("Median = ", median(summarized$n)),
                  linetype = "dashed", color = "red") +
  theme_light() 

disagree |> 
  group_by(disagree_pre, disagree_post, actinet_min) |> 
  summarize(n = sum(n)) |> 
  drop_na() |> 
  arrange(desc(n))

num = 
  disagree |> 
  group_by(disagree_pre, disagree_post, actinet_min) |> 
  summarize(n = sum(n)) |> 
  drop_na() |> 
  arrange(desc(n)) |> 
  ungroup() |> 
  slice(1:6) |> 
  summarize(n = sum(n)) |> 
  pull(n)

num / sum(disagree$n) 

# want to group by pre/post since middle is 50/50 shot 
disagree |> 
  group_by(disagree_pre, disagree_post) |> 
  summarize(n = sum(n)) |> 
  drop_na() |> 
  arrange(desc(n))

p = disagree |> 
  group_by(disagree_pre, disagree_post) |> 
  summarize(n = sum(n), .groups = "drop") |> 
  drop_na() |> 
  bind_rows(tibble(disagree_pre = "light", disagree_post = "light", n = 0)) |> 
  arrange(desc(n)) |> 
  mutate(pct = n / sum(n),
         lab  = formatC(100 * pct, digits = 1, format = "fg", flag = "#"),
         lab = sub("\\.$", "", lab), 
         disagree_pre = factor(disagree_pre, levels = c("sleep", "sed", "light", "mv"),
                               labels = c("Sleep", "Sedentary", "Light", "Moderate-vigorous")),
         disagree_post = factor(disagree_post, levels = c("sleep", "sed", "light", "mv"),
                               labels = c("Sleep", "Sedentary", "Light", "Moderate-vigorous"))) |> 
  ggplot(aes(y = disagree_post, x = disagree_pre, fill = pct, label = lab)) +
  geom_tile(color = "white") + 
  geom_label(fill = "white") +
  labs(title = "ActiNet split minutes",
       x = "Pre-split minute prediction", y = "Post-split minute prediction") +
  theme_minimal(base_size = 14) +
  scale_fill_viridis(option = "E") +
  theme(legend.position = "none")
p

png(here::here("figures", "actinet_disagree.png"), width = 12, height = 8, units = "in", res = 350)
p
dev.off()

# summarized |> 
#   group_by(SEQN) |> 
#   summarize(n = mean(n)) |> 
#   ggplot(aes(x = n)) +
#   geom_histogram(color = "black") +
#   labs(x = "Number of Disagree Minutes per Day", y = "Count") +
#   scale_x_continuous(breaks = seq(0, 80, 10)) +
#   geom_labelvline(aes(xintercept = median(summarized$n)), label = paste0("Median = ", median(summarized$n)),
#                   linetype = "dashed", color = "red") +
#   theme_light() 

