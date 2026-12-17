library(tidyverse)
library(patchwork)
subj = read_rds(here::here("results", "subj_df_include.rds"))

subj = 
  subj |> 
  mutate(cat_bmi = relevel(cat_bmi, ref = "Normal"))


## model steps 

model_steps = lm(steps ~ gender + cat_age + cat_race + cat_bmi,
                 data = subj)
model_steps |> 
  broom::tidy(conf.int = TRUE)

p_steps = 
  model_steps |> 
  broom::tidy(conf.int = TRUE) |> 
  filter(term != "(Intercept)") |> 
  mutate(category = case_when(
    grepl("age", term) ~ "age",
    grepl("bmi", term) ~ "bmi",
    grepl("race", term) ~ "race",
    .default = "gender"
  )) |> 
  mutate(term_name = c("Male",
                       "30-39", "40-49","50-59","60-69","70-79","80+", 
                       "NH Black",
                       "Hispanic", "Other race",
                       "Underweight",
                       "Overweight", 
                       "Obese"),
         term_name = factor(term_name, levels = c("Male",
                                                  "30-39", "40-49","50-59","60-69","70-79","80+", 
                                                  "NH Black",
                                                  "Hispanic", "Other race",
                                                  "Underweight",
                                                  "Overweight", 
                                                  "Obese"))) |> 
  ggplot(aes(x = estimate, y = term_name, color = category)) +
  geom_point(size = 2) + 
  geom_errorbar(aes(xmin = conf.low, xmax = conf.high), linewidth = 1.1, width = 0) +
  geom_vline(aes(xintercept = 0), linetype = "dashed") +
  labs(x = "Coefficient Estimate and 95% CI (x1000)", y = "Term", title = "Linear Regression Results: Steps") +
  scale_x_continuous(breaks = seq(-5000, 2000, 1000), labels = seq(-5, 2, 1)) +
  theme_light() +
  theme(legend.position = "none") +
  scale_color_manual(values = c("#290AD8FF", "#3FA0FFFF", "#F76D5EFF", "#A50021FF"))

## model mims 

model_mims = lm(nhanes_mims ~ gender + cat_age + cat_race + cat_bmi,
                 data = subj)
model_mims |> 
  broom::tidy(conf.int = TRUE)

p_mims = 
  model_mims |> 
  broom::tidy(conf.int = TRUE) |> 
  filter(term != "(Intercept)") |> 
  mutate(category = case_when(
    grepl("age", term) ~ "age",
    grepl("bmi", term) ~ "bmi",
    grepl("race", term) ~ "race",
    .default = "gender"
  )) |> 
  mutate(term_name = c("Male",
                       "30-39", "40-49","50-59","60-69","70-79","80+", 
                       "NH Black",
                       "Hispanic", "Other race",
                       "Underweight",
                       "Overweight", 
                       "Obese"),
         term_name = factor(term_name, levels = c("Male",
                                                  "30-39", "40-49","50-59","60-69","70-79","80+", 
                                                  "NH Black",
                                                  "Hispanic", "Other race",
                                                  "Underweight",
                                                  "Overweight", 
                                                  "Obese"))) |> 
  ggplot(aes(x = estimate, y = term_name, color = category)) +
  geom_point(size = 2) + 
  geom_errorbar(aes(xmin = conf.low, xmax = conf.high), linewidth = 1.1, width = 0) +
  geom_vline(aes(xintercept = 0), linetype = "dashed") +
  labs(x = "Coefficient Estimate and 95% CI (x1000)", y = "Term", title = "Linear Regression Results: MIMS") +
  scale_x_continuous(breaks = seq(-5000, 2000, 1000), labels = seq(-5, 2, 1)) +
  theme_light() +
  theme(legend.position = "none") +
  scale_color_manual(values = c("#290AD8FF", "#3FA0FFFF", "#F76D5EFF", "#A50021FF"))

png(here::here("figures", "linear_regs.png"), width = 12, height = 8, units = "in", res = 350)
p_mims + p_steps + plot_annotation(tag_levels = "A") + plot_layout(axes = "collect")
dev.off()
