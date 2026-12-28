library(tidyverse)
library(survey)
library(viridis)
library(patchwork)
library(ggridges)
rm(list = ls())
theme_set(theme_light(base_size = 14))
subj = read_rds(here::here("results", "subj_df_include.rds"))
subj_mod = read_rds(here::here("results", "subj_df_include_mod.rds"))

# create survey objects 
svy_df = svydesign(data=subj, id=~masked_variance_pseudo_psu, strata=~masked_variance_pseudo_stratum,
                   weights=~wt_4yr, nest=TRUE)    
svy_df_mod = svydesign(data=subj_mod, id=~masked_variance_pseudo_psu, strata=~masked_variance_pseudo_stratum,
                   weights=~wt_4yr, nest=TRUE)    

############
# mean plots 
############
# function to calculate survey-weighted means by age 
calc_by_age =
  function(var, df) {
    formula = as.formula(paste("~", var))
    total_by_age_gender = svyby(formula,
                                ~ age_in_years_at_screening + gender,
                                df,
                                svymean) %>%
      rename(mean = contains(var)) %>%
      mutate(metric = var)
}


means_df =
  map_dfr(.x = subj %>% dplyr::select(contains("actinet"), steps, nhanes_mims, ac) |> colnames(),
          .f = calc_by_age, df = svy_df)
means_df_mod =
  map_dfr(.x = subj_mod %>% dplyr::select(contains("actinet"), steps, nhanes_mims, ac) |> colnames(),
          .f = calc_by_age, df = svy_df_mod)

means =
  means_df |> mutate(type = "orig") |> 
  bind_rows(means_df_mod |> mutate(type = "modified"))

p_actinet = 
  means |> 
  filter(grepl("actinet", metric) & !grepl("step", metric)) |> 
  mutate(metric = factor(metric, levels = c("actinet_sleep", "actinet_sed", "actinet_light", "actinet_mv"),
                         labels = c("Sleep", "Sedentary", "Light", "Moderate-vigorous"))) %>%
  ggplot(aes(x = age_in_years_at_screening, y = mean, color = gender)) +
  facet_wrap(. ~ metric, scales = "free_y", nrow = 1) +
  geom_smooth(aes(linetype = type), se = FALSE, span = 0.75) +
  scale_color_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  scale_linetype_manual(values = c("solid", "dotted"), labels = c("ActiNet Modified", "ActiNet Original")) +
  theme(legend.position = "bottom",
        legend.title = element_blank(),
        text = element_text(size = 14),
        strip.text = element_text(size = 12),
        panel.grid.minor = element_blank()) +
  labs(x = "Age (years)", y = "Mean Time per Day (hours)",
       title = "Smoothed survey weighted mean daily time in category by sex") +
  scale_y_continuous(breaks=seq(0,1440, 30), labels = seq(0, 24, 0.5))+
  scale_x_continuous(breaks=seq(20,80,10)) 



steps_mims_ac = 
  means_df |> 
  filter(metric == "steps" | metric == "nhanes_mims" | metric == "ac") |> 
  mutate(mean = case_when( ## scale 
    metric %in% c("steps", "nhanes_mims") ~ mean / 1000,
    metric == "ac" ~ mean / 100000
  )) |> 
  mutate(metric = factor(metric, levels =c("steps", "nhanes_mims", "ac"), labels = c("Steps (x1000)", "MIMS (x1000)", "AC (x10^5)"))) |> 
  ggplot(aes(x = age_in_years_at_screening, y = mean, color = gender)) +
  facet_wrap(. ~ metric, scales = "free_y", nrow = 1, labeller = label_parsed) +
  geom_smooth(se = FALSE, span = 0.75, method = "loess", formula = "y ~ x") +
  scale_color_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  theme(legend.position = "bottom",
        legend.title = element_blank(),
        text =element_text(size = 14),
        strip.text = element_text(size = 12),
        panel.grid.minor = element_blank()) +
  labs(x = "Age (years)", y = "Mean per Day",
       title = "Smoothed survey weighted mean by sex") +
  scale_x_continuous(breaks=seq(20,80,10))


png(here::here("figures", "means_by_sex.png"), width = 12, height = 8, units = "in", res = 350)
p_actinet / steps_mims_ac + plot_annotation(tag_levels = "A") + plot_layout(guides = "collect") & theme(legend.position = "bottom")
dev.off()


############
# density plots; actinet modified
############ 

p1 = 
  subj_mod |> 
  group_by(cat_age, gender) |> 
  mutate(weight = wt_4yr / sum(wt_4yr)) |>  # normalize wts for density 
  ungroup() |>
  pivot_longer(cols = contains("actinet")) |> 
  filter(grepl("sleep|sed|light|mv", name) & !grepl("step", name)) |> 
  select(name, value, cat_age, gender, weight) |> 
  mutate(name = factor(name, levels = c("actinet_sleep", "actinet_sed", "actinet_light", "actinet_mv"),
                       labels = c("Sleep", "Sedentary", "Light", "Moderate-vigorous"))) |> 
  ggplot(aes(x = value, y= cat_age, fill = gender, color = gender)) +
  facet_wrap(.~name, nrow = 1, scales = "free_x") +
  geom_density_ridges(stat = "density", aes(height = after_stat(density), weight = weight),
                      bounds = c(0, Inf), alpha = 0.75) +
  scale_fill_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  scale_color_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  theme(legend.position = "bottom") +
  scale_x_continuous(breaks = seq(0, 1440, 120), labels = seq(0, 24, 2), name = "Hours Per Day") +
  labs(title = "Survey-Weighted Distributions of Mean Daily ActiNet Predictions by Age and Sex", y = "Age")

p2 = subj_mod |> 
  group_by(cat_age, gender) |> 
  mutate(weight = wt_4yr / sum(wt_4yr)) |>  # normalize wts for density 
  ungroup() |> 
  pivot_longer(cols = c("nhanes_mims", "steps", "ac"), names_to = "metric") |> 
  select(metric, value, cat_age, gender, weight) |> 
  mutate(value = case_when(
    metric %in% c("steps", "nhanes_mims") ~ value / 1000,
    metric == "ac" ~ value / 100000
  )) |> 
  mutate(metric = factor(metric, levels =c("steps", "nhanes_mims", "ac"), labels = c("Steps (x1000)", "MIMS (x1000)", "AC (x10^5)"))) |> 
  ggplot(aes(x = value, y= cat_age, fill = gender, color = gender)) +
  facet_wrap(.~metric, nrow = 1, scales = "free_x", labeller = label_parsed) +
  geom_density_ridges(stat = "density", aes(height = after_stat(density), weight = weight),
                      bounds = c(0, Inf), alpha = 0.75) +
  scale_fill_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  scale_color_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  theme(legend.position = "bottom") +
  labs(title = "Survey-Weighted Distributions of Mean Daily Steps/MIMS/AC by Age and Sex", y= "Age", x = "Daily Value")

png(here::here("figures", "dists_by_sex.png"), width = 12, height = 8, units = "in", res = 350)
p1 / p2 + plot_annotation(tag_levels = "A") + plot_layout(guides = "collect") & theme(legend.position = "bottom")
dev.off()

############
# numbers for manuscript
###########

means_df_mod |> 
  filter(metric == "actinet_mv", age_in_years_at_screening %in% c(20, 80)) 

means_df_mod |> 
  filter(metric == "actinet_sleep", age_in_years_at_screening %in% c(20, 80)) |> 
  mutate(mean = mean / 60)
  
means_df_mod |> 
  filter(metric == "actinet_sleep") |> 
  group_by(gender) |> 
  summarize(min = min(fitted_mean), 
            age = age_in_years_at_screening[fitted_mean == min])

means_df_mod|> 
  filter(metric == "actinet_sleep") |> 
  group_by(gender) |> 
  summarize(max = max(fitted_mean), 
            age = age_in_years_at_screening[fitted_mean == max])

means_df_mod |> 
  filter(metric == "actinet_light") |> 
  group_by(gender) |> 
  summarize(max = max(fitted_mean), 
            age = age_in_years_at_screening[fitted_mean == max])

means_df_mod |> 
  filter(metric == "actinet_light") |> 
  group_by(gender) |> 
  summarize(max = min(fitted_mean), 
            age = age_in_years_at_screening[fitted_mean == max])

means_df_mod |> 
  filter(metric == "actinet_light", gender == "Male") |> arrange((fitted_mean))

results_mod |> 
  filter(metric == "actinet_light", gender == "Female") |> arrange((fitted_mean))

results_mod |> 
  filter(metric == "actinet_mv") |> 
  group_by(age_in_years_at_screening) |> 
  summarize(diff = fitted_mean[gender == "Male"] / fitted_mean[gender == "Female"]) |> 
  arrange(diff)

results_mod |> 
  filter(metric == "steps") |> 
  group_by(gender) |> 
  summarize(max = max(fitted_mean),
            age = age_in_years_at_screening[fitted_mean == max])

results_mod |> 
  filter(metric == "steps") |> 
  group_by(gender) |> 
  summarize(max = min(fitted_mean),
            age = age_in_years_at_screening[fitted_mean == max])

results_mod |> 
  filter(metric == "nhanes_mims") |> 
  group_by(gender) |> 
  summarize(max = max(fitted_mean),
            age = age_in_years_at_screening[fitted_mean == max])

results_mod |> 
  filter(metric == "nhanes_mims") |> 
  group_by(gender) |> 
  summarize(max = min(fitted_mean),
            age = age_in_years_at_screening[fitted_mean == max])

  


