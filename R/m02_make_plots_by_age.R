library(tidyverse)
library(survey)
library(viridis)
library(patchwork)
library(ggridges)
theme_set(theme_light(base_size = 14))
subj = read_rds(here::here("results", "subj_df_include.rds"))
subj_sens = read_rds(here::here("results", "subj_df_include_sens.rds"))

svy_df = svydesign(data=subj, id=~masked_variance_pseudo_psu, strata=~masked_variance_pseudo_stratum,
                   weights=~wt_4yr, nest=TRUE)    
calc_by_age =
  function(var, df) {
    # var = "total_oaksteps"
    formula = as.formula(paste("~", var))
    total_by_age_gender = svyby(formula,
                                ~ age_in_years_at_screening + gender,
                                df,
                                svymean) %>%
      rename(mean = contains(var)) %>%
      mutate(metric = var)
  }

calc_by_age_coarse =
  function(var, df) {
    # var = "total_oaksteps"
    formula = as.formula(paste("~", var))
    total_by_age_gender = svyby(formula,
                                ~ cat_age + gender,
                                df,
                                svymean) %>%
      rename(mean = contains(var)) %>%
      mutate(metric = var)
  }

means_df =
  map_dfr(.x = subj %>% dplyr::select(contains("actinet"), steps, nhanes_mims, ac, log_ac) |> colnames(),
          .f = calc_by_age, df = svy_df)

# get smooths for means and confidence intervals
models = means_df %>%
  mutate(lb = mean - 1.96 * se,
         ub = mean + 1.96 * se) %>%
  tidyr::nest(data = -c(metric, gender)) %>%
  dplyr::mutate(
    m = purrr::map(data, loess, formula = mean ~ age_in_years_at_screening,
                   span = .75, na.action = na.exclude),
    fitted_mean = purrr::map(m, fitted),
    l = purrr::map(data, loess, formula = lb ~ age_in_years_at_screening,
                   span = .75, na.action = na.exclude),
    fitted_lb = purrr::map(l, fitted),
    u = purrr::map(data, loess, formula = ub ~ age_in_years_at_screening,
                   span = .75, na.action = na.exclude),
    fitted_ub = purrr::map(u, fitted)
  )

# Apply fitted y's as a new column
results = models %>%
  dplyr::select(-m, -l, -u) %>%
  tidyr::unnest(cols = c(data, contains("fitted")))


means_df_coarse =
  map_dfr(.x = subj %>% dplyr::select(contains("actinet"), steps, nhanes_mims, ac, log_ac) |> colnames(),
          .f = calc_by_age_coarse, df = svy_df)

# get smooths for means and confidence intervals
models_coarse = means_df_coarse %>%
  mutate(lb = mean - 1.96 * se,
         ub = mean + 1.96 * se) %>%
  tidyr::nest(data = -c(metric, gender)) 

# Apply fitted y's as a new column
results_coarse = models_coarse %>%
  # dplyr::select(-m, -l, -u) %>%
  tidyr::unnest(cols = c(data, contains("fitted")))



pa = 
  results %>%
  filter(grepl("actinet", metric) & !grepl("step", metric)) |> 
  mutate(metric = factor(metric, levels = c("actinet_sleep", "actinet_sed", "actinet_light", "actinet_mv"),
                         labels = c("Sleep", "Sedentary", "Light", "Moderate-vigorous"))) %>%
  ggplot(aes(x = age_in_years_at_screening, y = fitted_mean,
             ymin = fitted_lb, ymax = fitted_ub, color = gender, fill = gender)) +
  facet_wrap(. ~ metric, scales = "free_y", nrow = 1) +
  geom_line(linewidth = 1) +
  geom_ribbon(alpha = .2, linetype = 0) +
  scale_fill_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  scale_color_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  theme_light() +
  # scale_color_manual(values = col_vec, name = "Algorithm") +
  theme(legend.position = "bottom",
        legend.title = element_blank(),
        text =element_text(size = 14),
        strip.text = element_text(size = 12),
        panel.grid.minor = element_blank()) +
  labs(x = "Age (years)", y = "Mean Time Spent per Day (hours)",
       title = "Smoothed survey weighted mean daily time in category by sex") +
  scale_y_continuous(breaks=seq(0,1440, 30), labels = seq(0, 24, 0.5))+
  scale_x_continuous(breaks=seq(20,80,10)) 

results_coarse =
  results_coarse |> 
  mutate(age_in_years_at_screening = case_when(
    cat_age == "[18,30)" ~ 25,
    cat_age == "[30,40)" ~ 35,
    cat_age == "[40,50)" ~ 45,
    cat_age == "[50,60)" ~ 55,
    cat_age == "[60,70)" ~ 65,
    cat_age == "[70,80)" ~ 75,
    cat_age == "80+" ~ 80,
  )) 

rc_temp = 
  results_coarse |> 
  filter(grepl("actinet", metric) & !grepl("step", metric)) |> 
  mutate(metric = factor(metric, levels = c("actinet_sleep", "actinet_sed", "actinet_light", "actinet_mv"),
                         labels = c("Sleep", "Sedentary", "Light", "Moderate-vigorous"))) 
  
results %>%
  filter(grepl("actinet", metric) & !grepl("step", metric)) |> 
  mutate(metric = factor(metric, levels = c("actinet_sleep", "actinet_sed", "actinet_light", "actinet_mv"),
                         labels = c("Sleep", "Sedentary", "Light", "Moderate-vigorous"))) %>%
  ggplot() +
  facet_wrap(. ~ metric, scales = "free_y", nrow = 1) +
  geom_line(aes(x = age_in_years_at_screening, y = fitted_mean, color = gender), linewidth = 1) +
  geom_point(data = rc_temp, aes(x = age_in_years_at_screening, y = mean, color = gender)) +
  geom_errorbar(data = rc_temp, aes(x = age_in_years_at_screening, ymin = lb, ymax = ub, color = gender)) +
  scale_color_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  theme_light() +
  theme(legend.position = "bottom",
        legend.title = element_blank(),
        text =element_text(size = 14),
        strip.text = element_text(size = 12),
        panel.grid.minor = element_blank()) +
  labs(x = "Age (years)", y = "Mean Time Spent per Day (hours)",
       title = "Smoothed survey weighted mean daily time in category by sex") +
  scale_y_continuous(breaks=seq(0,1440, 30), labels = seq(0, 24, 0.5))+
  scale_x_continuous(breaks=seq(20,80,10)) 

pa


## sensitivity 
svy_df = svydesign(data=subj_sens, id=~masked_variance_pseudo_psu, strata=~masked_variance_pseudo_stratum,
                   weights=~wt_4yr, nest=TRUE)    

means_df =
  map_dfr(.x = subj_sens %>% dplyr::select(contains("actinet"), steps, nhanes_mims, ac, log_ac) |> colnames(),
          .f = calc_by_age, df = svy_df)

# get smooths for means and confidence intervals
models = means_df %>%
  mutate(lb = mean - 1.96 * se,
         ub = mean + 1.96 * se) %>%
  tidyr::nest(data = -c(metric, gender)) %>%
  dplyr::mutate(
    m = purrr::map(data, loess, formula = mean ~ age_in_years_at_screening,
                   span = .75, na.action = na.exclude),
    fitted_mean = purrr::map(m, fitted),
    l = purrr::map(data, loess, formula = lb ~ age_in_years_at_screening,
                   span = .75, na.action = na.exclude),
    fitted_lb = purrr::map(l, fitted),
    u = purrr::map(data, loess, formula = ub ~ age_in_years_at_screening,
                   span = .75, na.action = na.exclude),
    fitted_ub = purrr::map(u, fitted)
  )

# Apply fitted y's as a new column
results_sens = models %>%
  dplyr::select(-m, -l, -u) %>%
  tidyr::unnest(cols = c(data, contains("fitted")))

p_sens = 
  results |> 
  mutate(type = "orig") |> 
  bind_rows(results_sens |> mutate(type = "modified")) |> 
  filter(grepl("actinet", metric) & !grepl("step", metric)) |> 
  mutate(metric = factor(metric, levels = c("actinet_sleep", "actinet_sed", "actinet_light", "actinet_mv"),
                         labels = c("Sleep", "Sedentary", "Light", "Moderate-vigorous"))) %>%
  ggplot(aes(x = age_in_years_at_screening, y = fitted_mean,
             ymin = fitted_lb, ymax = fitted_ub, color = gender, fill = gender)) +
  facet_wrap(. ~ metric, scales = "free_y", nrow = 1) +
  geom_line(linewidth = 1, aes(linetype = type)) +
  # geom_ribbon(alpha = .2, linetype = 0, aes(group = interaction(gender, type))) +
  scale_fill_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  scale_color_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  scale_linetype_manual(values = c("solid", "dotted"), labels = c("ActiNet Modified", "ActiNet Original")) +
  theme_light() +
  # scale_color_manual(values = col_vec, name = "Algorithm") +
  theme(legend.position = "bottom",
        legend.title = element_blank(),
        text =element_text(size = 14),
        strip.text = element_text(size = 12),
        panel.grid.minor = element_blank()) +
  labs(x = "Age (years)", y = "Mean Time Spent per Day (hours)",
       title = "Smoothed survey weighted mean daily time in category by sex") +
  scale_y_continuous(breaks=seq(0,1440, 30), labels = seq(0, 24, 0.5))+
  scale_x_continuous(breaks=seq(20,80,10)) 



steps_mims = 
  results %>%
  filter(metric == "steps" | metric == "nhanes_mims" | metric == "ac" | metric == "log_ac") |> 
  mutate(metric = factor(metric, levels =c("steps", "nhanes_mims", "ac", "log_ac"), labels = c("Steps", "MIMS", "AC", "Log AC"))) |> 
  ggplot(aes(x = age_in_years_at_screening, y = fitted_mean,
             ymin = fitted_lb, ymax = fitted_ub, color = gender, fill = gender)) +
  facet_wrap(. ~ metric, scales = "free_y", nrow = 1) +
  geom_line(linewidth = 1) +
  # geom_ribbon(alpha = .2, linetype = 0) +
  scale_fill_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  scale_color_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  theme_light() +
  theme(legend.position = "bottom",
        legend.title = element_blank(),
        text =element_text(size = 14),
        strip.text = element_text(size = 12),
        panel.grid.minor = element_blank()) +
  labs(x = "Age (years)", y = "Mean per Day (x100)",
       title = "Smoothed survey weighted mean by sex") +
  # scale_y_continuous(breaks=seq(0, 20000, 1000), labels = seq(0, 200, 10))+
  scale_x_continuous(breaks=seq(20,80,10))

p_sens
png(here::here("figures", "means_by_sex.png"), width = 12, height = 8, units = "in", res = 350)
p_sens / steps_mims + plot_annotation(tag_levels = "A") + plot_layout(guides = "collect") & theme(legend.position = "bottom")
dev.off()
# 
# png(here::here("figures", "means_by_sex_sensitivity.png"), width = 12, height = 8, units = "in", res = 350)
# p_sens
# dev.off()


p1 = 
  subj |> 
  pivot_longer(cols = contains("actinet")) |> 
  filter(grepl("sleep|sed|light|mv", name) & !grepl("step", name)) |> 
  select(name, value, cat_age, gender) |> 
  mutate(name = factor(name, levels = c("actinet_sleep", "actinet_sed", "actinet_light", "actinet_mv"),
                       labels = c("Sleep", "Sedentary", "Light", "Moderate-vigorous"))) |> 
  ggplot(aes(x = value, y= cat_age, fill = gender, color = gender)) +
  facet_wrap(.~name, nrow = 1, scales = "free_x") +
  geom_density_ridges(alpha = .75) +
  scale_fill_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  scale_color_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  theme_light() +
  theme(legend.position = "bottom") +
  scale_x_continuous(breaks = seq(0, 1440, 120), labels = seq(0, 24, 2), name = "Hours Per Day") +
  labs(title = "Unweighted Distributions of Time per Day by Age and Sex", y = "Age")

p2 = subj |> 
  pivot_longer(cols = c("nhanes_mims", "steps"), names_to = "metric") |> 
  select(metric, value, cat_age, gender) |> 
  mutate(metric = factor(metric, levels =c("steps", "nhanes_mims"), labels = c("Steps", "MIMS"))) |> 
  ggplot(aes(x = value/1000, y= cat_age, fill = gender, color = gender)) +
  facet_wrap(.~metric, nrow = 1, scales = "free_x") +
  geom_density_ridges(alpha = .75) +
  scale_fill_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  scale_color_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  theme_light() +
  theme(legend.position = "bottom") +
  # scale_x_continuous(breaks = seq(0, 1440, 120), labels = seq(0, 24, 2), name = "Hours Per Day") +
  labs(title = "Unweighted Distributions of Steps/MIMS per Day by Age and Sex", y= "Age", x = "Daily Value (x1000)")

png(here::here("figures", "dists_by_sex.png"), width = 12, height = 8, units = "in", res = 350)
p1 / p2 + plot_annotation(tag_levels = "A") + plot_layout(guides = "collect") & theme(legend.position = "bottom")
dev.off()


p1 = 
  subj_sens |> 
  pivot_longer(cols = contains("actinet")) |> 
  filter(grepl("sleep|sed|light|mv", name) & !grepl("step", name)) |> 
  select(name, value, cat_age, gender) |> 
  mutate(name = factor(name, levels = c("actinet_sleep", "actinet_sed", "actinet_light", "actinet_mv"),
                       labels = c("Sleep", "Sedentary", "Light", "Moderate-vigorous"))) |> 
  ggplot(aes(x = value, y= cat_age, fill = gender, color = gender)) +
  facet_wrap(.~name, nrow = 1, scales = "free_x") +
  geom_density_ridges(alpha = .75) +
  scale_fill_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  scale_color_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  theme_light() +
  theme(legend.position = "bottom") +
  scale_x_continuous(breaks = seq(0, 1440, 120), labels = seq(0, 24, 2), name = "Hours Per Day") +
  labs(title = "Unweighted Distributions of Time per Day by Age and Sex", y = "Age")

p2 = subj_sens |> 
  pivot_longer(cols = c("nhanes_mims", "steps"), names_to = "metric") |> 
  select(metric, value, cat_age, gender) |> 
  mutate(metric = factor(metric, levels =c("steps", "nhanes_mims"), labels = c("Steps", "MIMS"))) |> 
  ggplot(aes(x = value/1000, y= cat_age, fill = gender, color = gender)) +
  facet_wrap(.~metric, nrow = 1, scales = "free_x") +
  geom_density_ridges(alpha = .75) +
  scale_fill_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  scale_color_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  theme_light() +
  theme(legend.position = "bottom") +
  # scale_x_continuous(breaks = seq(0, 1440, 120), labels = seq(0, 24, 2), name = "Hours Per Day") +
  labs(title = "Unweighted Distributions of Steps/MIMS per Day by Age and Sex", y= "Age", x = "Daily Value (x1000)")

png(here::here("figures", "dists_by_sex_sens.png"), width = 12, height = 8, units = "in", res = 350)
p1 / p2 + plot_annotation(tag_levels = "A") + plot_layout(guides = "collect") & theme(legend.position = "bottom")
dev.off()

## weight them 

subj |> 
  pivot_longer(cols = contains("actinet")) |> 
  filter(grepl("sleep|sed|light|mv", name) & !grepl("step", name)) |> 
  select(name, value, cat_age, gender) |> 
  mutate(name = factor(name, levels = c("actinet_sleep", "actinet_sed", "actinet_light", "actinet_mv"),
                       labels = c("Sleep", "Sedentary", "Light", "Moderate-vigorous"))) |> 
  ggplot(aes(x = value, y= cat_age, fill = gender, color = gender)) +
  facet_wrap(.~name, nrow = 1, scales = "free_x") +
  geom_density_ridges(alpha = .75) +
  scale_fill_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  scale_color_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  theme_light() +
  theme(legend.position = "bottom") +
  scale_x_continuous(breaks = seq(0, 1440, 120), labels = seq(0, 24, 2), name = "Hours Per Day") +
  labs(title = "Unweighted Distributions of Time per Day by Age and Sex", y = "Age")

p2 = subj |> 
  pivot_longer(cols = c("nhanes_mims", "steps"), names_to = "metric") |> 
  select(metric, value, cat_age, gender) |> 
  mutate(metric = factor(metric, levels =c("steps", "nhanes_mims"), labels = c("Steps", "MIMS"))) |> 
  ggplot(aes(x = value/1000, y= cat_age, fill = gender, color = gender)) +
  facet_wrap(.~metric, nrow = 1, scales = "free_x") +
  geom_density_ridges(alpha = .75) +
  scale_fill_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  scale_color_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  theme_light() +
  theme(legend.position = "bottom") +
  # scale_x_continuous(breaks = seq(0, 1440, 120), labels = seq(0, 24, 2), name = "Hours Per Day") +
  labs(title = "Unweighted Distributions of Steps/MIMS per Day by Age and Sex", y= "Age", x = "Daily Value (x1000)")

png(here::here("figures", "dists_by_sex_unweighted.png"), width = 12, height = 8, units = "in", res = 350)
p1 / p2 + plot_annotation(tag_levels = "A") + plot_layout(guides = "collect") & theme(legend.position = "bottom")
dev.off()


p1 = 
  subj_sens |> 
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
  # geom_density_ridges(alpha = .75, aes(weight = weight), bounds = c(0, Inf)) +
  scale_fill_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  scale_color_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  theme_light() +
  theme(legend.position = "bottom") +
  scale_x_continuous(breaks = seq(0, 1440, 120), labels = seq(0, 24, 2), name = "Hours Per Day") +
  labs(title = "Survey-Weighted Distributions of ActiNet Predictions by Age and Sex", y = "Age")

p2 = subj_sens |> 
  group_by(cat_age, gender) |> 
  mutate(weight = wt_4yr / sum(wt_4yr)) |>  # normalize wts for density 
  ungroup() |> 
  pivot_longer(cols = c("nhanes_mims", "steps", "ac", "log_ac"), names_to = "metric") |> 
  select(metric, value, cat_age, gender, weight) |> 
  mutate(metric = factor(metric, levels =c("steps", "nhanes_mims", "ac", "log_ac"), labels = c("Steps", "MIMS", "AC", "Log AC"))) |> 
  ggplot(aes(x = value/1000, y= cat_age, fill = gender, color = gender)) +
  facet_wrap(.~metric, nrow = 1, scales = "free_x") +
  geom_density_ridges(stat = "density", aes(height = after_stat(density), weight = weight),
                      bounds = c(0, Inf), alpha = 0.75) +
  scale_fill_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  scale_color_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  theme_light() +
  theme(legend.position = "bottom") +
  labs(title = "Survey-Weighted Distributions of Mean Daily Steps/MIMS by Age and Sex", y= "Age", x = "Daily Value (x1000)")

png(here::here("figures", "dists_by_sex.png"), width = 12, height = 8, units = "in", res = 350)
p1 / p2 + plot_annotation(tag_levels = "A") + plot_layout(guides = "collect") & theme(legend.position = "bottom")
dev.off()

### numbers for manuscript

results_sens |> 
  filter(metric == "actinet_mv", age_in_years_at_screening %in% c(20, 80)) 

results_sens |> 
  filter(metric == "actinet_sleep") |> 
  group_by(gender) |> 
  summarize(min = min(fitted_mean), 
            age = age_in_years_at_screening[fitted_mean == min])

results_sens |> 
  filter(metric == "actinet_sleep") |> 
  group_by(gender) |> 
  summarize(max = max(fitted_mean), 
            age = age_in_years_at_screening[fitted_mean == max])

results_sens |> 
  filter(metric == "actinet_light") |> 
  group_by(gender) |> 
  summarize(max = max(fitted_mean), 
            age = age_in_years_at_screening[fitted_mean == max])

results_sens |> 
  filter(metric == "actinet_light") |> 
  group_by(gender) |> 
  summarize(max = min(fitted_mean), 
            age = age_in_years_at_screening[fitted_mean == max])

results_sens |> 
  filter(metric == "actinet_light", gender == "Male") |> arrange((fitted_mean))

results_sens |> 
  filter(metric == "actinet_light", gender == "Female") |> arrange((fitted_mean))

results_sens |> 
  filter(metric == "actinet_mv") |> 
  group_by(age_in_years_at_screening) |> 
  summarize(diff = fitted_mean[gender == "Male"] / fitted_mean[gender == "Female"]) |> 
  arrange(diff)

results_sens |> 
  filter(metric == "steps") |> 
  group_by(gender) |> 
  summarize(max = max(fitted_mean),
            age = age_in_years_at_screening[fitted_mean == max])

results_sens |> 
  filter(metric == "steps") |> 
  group_by(gender) |> 
  summarize(max = min(fitted_mean),
            age = age_in_years_at_screening[fitted_mean == max])

results_sens |> 
  filter(metric == "nhanes_mims") |> 
  group_by(gender) |> 
  summarize(max = max(fitted_mean),
            age = age_in_years_at_screening[fitted_mean == max])

results_sens |> 
  filter(metric == "nhanes_mims") |> 
  group_by(gender) |> 
  summarize(max = min(fitted_mean),
            age = age_in_years_at_screening[fitted_mean == max])

  

## ---- activity counts and log10 activity counts ----
## `results` (original-label subj) is used because ac / log_ac do not depend on the ActiNet labels
ac_panel = 
  results %>%
  filter(metric %in% c("ac", "log_ac")) |> 
  mutate(metric = factor(metric, levels = c("ac", "log_ac"), 
                         labels = c("Activity counts", "log10 activity counts"))) |> 
  ggplot(aes(x = age_in_years_at_screening, y = fitted_mean,
             ymin = fitted_lb, ymax = fitted_ub, color = gender, fill = gender)) +
  facet_wrap(. ~ metric, scales = "free_y") +
  geom_line(linewidth = 1) +
  scale_fill_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  scale_color_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  theme_light() +
  theme(legend.position = "bottom",
        legend.title = element_blank(),
        text =element_text(size = 14),
        strip.text = element_text(size = 12),
        panel.grid.minor = element_blank()) +
  labs(x = "Age (years)", y = "Mean per Day",
       title = "Smoothed survey weighted mean by sex") +
  scale_y_continuous(labels = scales::label_comma()) +
  scale_x_continuous(breaks=seq(20,80,10))

png(here::here("figures", "means_by_sex_ac.png"), width = 12, height = 5, units = "in", res = 350)
ac_panel
dev.off()

p_ac_dist = subj |> 
  pivot_longer(cols = c("ac", "log_ac"), names_to = "metric") |> 
  select(metric, value, cat_age, gender) |> 
  mutate(metric = factor(metric, levels = c("ac", "log_ac"), 
                         labels = c("Activity counts (x1000)", "log10 activity counts (x1000)"))) |> 
  ggplot(aes(x = value/1000, y = cat_age, fill = gender, color = gender)) +
  facet_wrap(.~metric, nrow = 1, scales = "free_x") +
  geom_density_ridges(alpha = .75) +
  scale_fill_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  scale_color_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  theme_light() +
  theme(legend.position = "bottom") +
  labs(title = "Unweighted distributions of activity counts by age and sex", x = "Per day", y = "Age")

png(here::here("figures", "dists_ac.png"), width = 12, height = 6, units = "in", res = 350)
p_ac_dist
dev.off()
