library(tidyverse)
library(svyfosr)
library(patchwork)
rm(list = ls())
if (!dir.exists(here::here("results", "models"))) dir.create(here::here("results", "models"))
force = FALSE
theme_set(theme_light(base_size = 14))

if (!file.exists(here::here("results", "models", "fosr_mims.rds")) || force ) {
  mims_sl = read_rds(here::here("data", "mims_1440_valid_persub.rds")) |> 
    select(starts_with("min"), gender, cat_age_coarse, cat_race, cat_bmi_coarse, psu, strata, wt_4yr) |> 
    filter(!is.na(cat_bmi_coarse))
  
  mims_mat = mims_sl |>
    dplyr::select(starts_with("min")) |>
    as.matrix()
  
  mims_sl = mims_sl |> 
    dplyr::select(-starts_with("min")) |>
    mutate(y_mat = mims_mat) |> 
    rename(weight = wt_4yr) |> 
    select(y_mat, gender, cat_age_coarse, cat_race, cat_bmi_coarse,
           psu, strata, weight) 
  
  model_fit = svyfosr::svyfui(y_mat ~ gender + cat_age_coarse + cat_race + cat_bmi_coarse,
                              data = mims_sl,
                              weights = weight,
                              family = gaussian(),
                              boot_type = "BRR",
                              num_boots = 500,
                              parallel = TRUE,
                              nknots_min = 20,
                              nknots_min_fpca = 35,
                              n_cores = parallelly::availableCores() - 1,
                              seed = 2213)
  
  write_rds(model_fit, here::here("results", "models", "fosr_mims.rds"))
} else model_fit = read_rds(here::here("results", "models", "fosr_mims.rds"))


if (!file.exists(here::here("results", "models", "fosr_steps.rds")) || force ) {
  steps_sl = read_rds(here::here("data", "steps_1440_valid_persub.rds")) |> 
    select(starts_with("min"), gender, cat_age_coarse, cat_race, cat_bmi_coarse, psu, strata, wt_4yr) |> 
    filter(!is.na(cat_bmi_coarse))
  
  steps_mat = steps_sl |>
    dplyr::select(starts_with("min")) |>
    as.matrix()
  
  steps_sl = steps_sl |> 
    dplyr::select(-starts_with("min")) |>
    mutate(y_mat = steps_mat) |> 
    rename(weight = wt_4yr)
  
  model_fit_steps = svyfosr::svyfui(y_mat ~ gender + cat_age_coarse + cat_race + cat_bmi_coarse,
                              data = steps_sl,
                              weights = weight,
                              family = gaussian(),
                              boot_type = "BRR",
                              num_boots = 500,
                              parallel = TRUE,
                              nknots_min = 20,
                              nknots_min_fpca = 35,
                              n_cores = parallelly::availableCores() - 1,
                              seed = 2213)
  
  write_rds(model_fit_steps, here::here("results", "models", "fosr_steps.rds"))
} else model_fit_steps = read_rds(here::here("results", "models", "fosr_steps.rds"))

if (!file.exists(here::here("results", "models", "fosr_ac.rds")) || force ) {
  ac_sl = read_rds(here::here("data", "ac_1440_valid_persub.rds")) |> 
    select(starts_with("min"), gender, cat_age_coarse, cat_race, cat_bmi_coarse, psu, strata, wt_4yr) |> 
    filter(!is.na(cat_bmi_coarse))
  
  ac_mat = ac_sl |>
    dplyr::select(starts_with("min")) |>
    as.matrix()
  
  ac_sl = ac_sl |> 
    dplyr::select(-starts_with("min")) |>
    mutate(y_mat = ac_mat) |> 
    rename(weight = wt_4yr)
  
  model_fit_ac = svyfosr::svyfui(y_mat ~ gender + cat_age_coarse + cat_race + cat_bmi_coarse,
                              data = ac_sl,
                              weights = weight,
                              family = gaussian(),
                              boot_type = "BRR",
                              num_boots = 500,
                              parallel = TRUE,
                              nknots_min = 20,
                              nknots_min_fpca = 35,
                              n_cores = parallelly::availableCores() - 1,
                              seed = 2213)
  
  write_rds(model_fit_ac, here::here("results", "models", "fosr_ac.rds"))
} else model_fit_ac = read_rds(here::here("results", "models", "fosr_ac.rds"))



mims_coef = model_fit$tidy_df
steps_coef = model_fit_steps$tidy_df
ac_coef = model_fit_ac$tidy_df 
# paletteer_d("colorBlindness::Blue2DarkRed12Steps")

p_mims =
  mims_coef |> 
  filter(var_name == "genderMale") |> 
  ggplot(aes(x = l, y = beta_hat)) +
  geom_ribbon(aes(ymin = lower_joint, ymax = upper_joint, fill = "Joint"), alpha = .25) +
  geom_ribbon(aes(ymin = lower_pw, ymax = upper_pw, fill = "Pointwise"), alpha = .5) +
  geom_line(linewidth = 1.1) +
  scale_x_continuous(breaks = seq(120, 1440, 240), labels = c("02:00", "06:00", "10:00", "14:00", "18:00", "22:00")) +
  labs(x = "Time of Day", y = "Male minus Female", title = "Difference in MIMS") +
  scale_y_continuous(breaks = seq(-2, 1.5, .5)) +
  geom_hline(aes(yintercept = 0), color = "#666666", linetype = "dashed", linewidth = 1.1) +
  scale_fill_manual(values = c("Joint" = "#72D9FFFF", "Pointwise" = "#3FA0FFFF"),
                    name = "Confidence Band Type")  +
  theme(legend.position = "bottom")
  
p_steps = 
  steps_coef |> 
  filter(var_name == "genderMale") |> 
  ggplot(aes(x = l, y = beta_hat)) +
  geom_ribbon(aes(ymin = lower_joint, ymax = upper_joint, fill = "Joint"), alpha = .25) +
  geom_ribbon(aes(ymin = lower_pw, ymax = upper_pw, fill = "Pointwise"), alpha = .5) +
  geom_line(linewidth = 1.1) +
  scale_x_continuous(breaks = seq(120, 1440, 240), labels = c("02:00", "06:00", "10:00", "14:00", "18:00", "22:00")) +
  labs(x = "Time of Day", y = "Male minus Female", title = "Difference in Steps") +
  scale_y_continuous(breaks = seq(-2, 10, .5)) +
  geom_hline(aes(yintercept = 0), color = "#666666", linetype = "dashed", linewidth = 1.1) +
  scale_fill_manual(values = c("Joint" = "#72D9FFFF", "Pointwise" = "#3FA0FFFF"),
                    name = "Confidence Band Type")  +
  theme(legend.position = "bottom")

p_ac = 
  ac_coef |> 
  filter(var_name == "genderMale") |> 
  ggplot(aes(x = l, y = beta_hat)) +
  geom_ribbon(aes(ymin = lower_joint, ymax = upper_joint, fill = "Joint"), alpha = .25) +
  geom_ribbon(aes(ymin = lower_pw, ymax = upper_pw, fill = "Pointwise"), alpha = .5) +
  geom_line(linewidth = 1.1) +
  scale_x_continuous(breaks = seq(120, 1440, 240), labels = c("02:00", "06:00", "10:00", "14:00", "18:00", "22:00")) +
  labs(x = "Time of Day", y = "Male minus Female", title = "Difference in Activity Counts") +
  geom_hline(aes(yintercept = 0), color = "#666666", linetype = "dashed", linewidth = 1.1) +
  scale_fill_manual(values = c("Joint" = "#72D9FFFF", "Pointwise" = "#3FA0FFFF"),
                    name = "Confidence Band Type")  +
  theme(legend.position = "bottom")

p_steps + p_mims + p_ac + plot_layout(guides = "collect", axes = "collect") & theme(legend.position = "bottom")

## show intercepts 

p_mims_int =
  mims_coef |> 
  filter(var_name == "(Intercept)") |> 
  ggplot(aes(x = l, y = beta_hat)) +
  geom_ribbon(aes(ymin = lower_joint, ymax = upper_joint, fill = "Joint"), alpha = .25) +
  geom_ribbon(aes(ymin = lower_pw, ymax = upper_pw, fill = "Pointwise"), alpha = .5) +
  geom_line(linewidth = 1.1) +
  scale_x_continuous(breaks = seq(120, 1440, 240), labels = c("02:00", "06:00", "10:00", "14:00", "18:00", "22:00")) +
  labs(x = "Time of Day", y = "Mean in Reference Group", title = "MIMS Intercept") +
  # scale_y_continuous(breaks = seq(-2, 1.5, .5)) +
  geom_hline(aes(yintercept = 0), color = "#666666", linetype = "dashed", linewidth = 1.1) +
  scale_fill_manual(values = c("Joint" = "#72D9FFFF", "Pointwise" = "#3FA0FFFF"),
                    name = "Confidence Band Type")  +
  theme(legend.position = "bottom")

p_steps_int = 
  steps_coef |> 
  filter(var_name == "(Intercept)") |> 
  ggplot(aes(x = l, y = beta_hat)) +
  geom_ribbon(aes(ymin = lower_joint, ymax = upper_joint, fill = "Joint"), alpha = .25) +
  geom_ribbon(aes(ymin = lower_pw, ymax = upper_pw, fill = "Pointwise"), alpha = .5) +
  geom_line(linewidth = 1.1) +
  scale_x_continuous(breaks = seq(120, 1440, 240), labels = c("02:00", "06:00", "10:00", "14:00", "18:00", "22:00")) +
  labs(x = "Time of Day", y = "Mean in Reference Group", title = "Steps Intercept") +
  scale_y_continuous(breaks = seq(-2, 12, 2)) +
  geom_hline(aes(yintercept = 0), color = "#666666", linetype = "dashed", linewidth = 1.1) +
  scale_fill_manual(values = c("Joint" = "#72D9FFFF", "Pointwise" = "#3FA0FFFF"),
                    name = "Confidence Band Type")  +
  theme(legend.position = "bottom")

p_ac_int = 
  ac_coef |> 
  filter(var_name == "(Intercept)") |> 
  ggplot(aes(x = l, y = beta_hat)) +
  geom_ribbon(aes(ymin = lower_joint, ymax = upper_joint, fill = "Joint"), alpha = .25) +
  geom_ribbon(aes(ymin = lower_pw, ymax = upper_pw, fill = "Pointwise"), alpha = .5) +
  geom_line(linewidth = 1.1) +
  scale_x_continuous(breaks = seq(120, 1440, 240), labels = c("02:00", "06:00", "10:00", "14:00", "18:00", "22:00")) +
  labs(x = "Time of Day", y = "Mean in Reference Group", title = "AC Intercept") +
  geom_hline(aes(yintercept = 0), color = "#666666", linetype = "dashed", linewidth = 1.1) +
  scale_fill_manual(values = c("Joint" = "#72D9FFFF", "Pointwise" = "#3FA0FFFF"),
                    name = "Confidence Band Type")  +
  theme(legend.position = "bottom")

png(here::here("figures", "fosr_res.png"), width = 12, height = 10, units = "in", res = 350)
p_steps + p_mims + p_ac + p_steps_int + p_mims_int + p_ac_int + plot_layout(guides = "collect", axes = "collect") + plot_annotation(tag_levels = "A") & theme(legend.position = "bottom")
dev.off()

p1 = ac_coef |> 
  filter(var_name == "(Intercept)") |> 
  mutate(var = "AC") |> 
  bind_rows(mims_coef |> filter(var_name == "(Intercept)") |> 
              mutate(var = "MIMS")) |> 
  bind_rows(steps_coef |> filter(var_name == "(Intercept)") |> 
              mutate(var = "Steps")) |> 
  mutate(var =factor(var, levels=c("Steps", "MIMS", "AC"))) |> 
  ggplot(aes(x = l, y = beta_hat)) +
  facet_wrap(.~var, nrow = 1, scales = "free_y") + 
  geom_ribbon(aes(ymin = lower_joint, ymax = upper_joint, fill = "Joint"), alpha = .25) +
  geom_ribbon(aes(ymin = lower_pw, ymax = upper_pw, fill = "Pointwise"), alpha = .5) +
  geom_line(linewidth = 1.1) +
  scale_x_continuous(breaks = seq(120, 1440, 240), labels = c("02:00", "06:00", "10:00", "14:00", "18:00", "22:00")) +
  labs(x = "Time of Day", y = "Mean in Reference Group", title = "Functional Intercepts") +
  geom_hline(aes(yintercept = 0), color = "#666666", linetype = "dashed", linewidth = 1.1) +
  scale_fill_manual(values = c("Joint" = "#72D9FFFF", "Pointwise" = "#3FA0FFFF"),
                    name = "Confidence Band Type")  +
  theme(legend.position = "bottom")

p2 = ac_coef |> 
  filter(var_name == "genderMale") |> 
  mutate(var = "AC") |> 
  bind_rows(mims_coef |> filter(var_name == "genderMale") |> 
              mutate(var = "MIMS")) |> 
  bind_rows(steps_coef |> filter(var_name == "genderMale") |> 
              mutate(var = "Steps")) |> 
  mutate(var =factor(var, levels=c("Steps", "MIMS", "AC"))) |> 
  ggplot(aes(x = l, y = beta_hat)) +
  facet_wrap(.~var, nrow = 1, scales = "free_y") + 
  geom_ribbon(aes(ymin = lower_joint, ymax = upper_joint, fill = "Joint"), alpha = .25) +
  geom_ribbon(aes(ymin = lower_pw, ymax = upper_pw, fill = "Pointwise"), alpha = .5) +
  geom_line(linewidth = 1.1) +
  scale_x_continuous(breaks = seq(120, 1440, 240), labels = c("02:00", "06:00", "10:00", "14:00", "18:00", "22:00")) +
  labs(x = "Time of Day", y = "Mean in Reference Group", title = "Functional Coefficients") +
  geom_hline(aes(yintercept = 0), color = "#666666", linetype = "dashed", linewidth = 1.1) +
  scale_fill_manual(values = c("Joint" = "#72D9FFFF", "Pointwise" = "#3FA0FFFF"),
                    name = "Confidence Band Type")  +
  theme(legend.position = "bottom")
png(here::here("figures", "fosr_res.png"), width = 12, height = 10, units = "in", res = 350)
p2 / p1 + plot_layout(guides = "collect", axes = "collect") + plot_annotation(tag_levels = "A") & theme(legend.position = "bottom")
dev.off()

## supplement fig 
p_mims_supp =
  mims_coef |> 
  filter(var_name != "(Intercept)") |>
  mutate(var_name = factor(var_name, levels = c("cat_age_coarse[30,40)", "cat_age_coarse[40,50)", "cat_age_coarse[50,60)",
                                                "cat_age_coarse[60,70)", "cat_age_coarse70+",
                                                "cat_raceNH Black", "cat_raceHispanic","cat_raceOther", "cat_bmi_coarseOverweight/Obese", "genderMale"),
                           labels = c("Age 30-39", "Age 40-49", "Age 50-59", "Age 60-69", "Age 70+", 
                                      "Non-Hispanic Black", "Hispanic", "Other race", "Overweight/obese BMI", "Male"))) |> 
  ggplot(aes(x = l, y = beta_hat)) +
  geom_ribbon(aes(ymin = lower_joint, ymax = upper_joint, fill = "Joint"), alpha = .25) +
  geom_ribbon(aes(ymin = lower_pw, ymax = upper_pw, fill = "Pointwise"), alpha = .5) +
  geom_line(linewidth = 1.1) +
  facet_wrap(.~var_name, nrow = 2) +
  scale_x_continuous(breaks = seq(120, 1440, 360), labels = c("02:00", "08:00", "14:00", "20:00")) +
  labs(x = "Time of Day", y = "Male minus Female", title = "Difference in MIMS") +
  scale_y_continuous(breaks = seq(-10, 10, 2)) +
  geom_hline(aes(yintercept = 0), color = "#666666", linetype = "dashed", linewidth = 1.1) +
  scale_fill_manual(values = c("Joint" = "#72D9FFFF", "Pointwise" = "#3FA0FFFF"),
                    name = "Confidence Band Type")  +
  theme(legend.position = "bottom")
  
p_steps_supp =
  steps_coef |> 
    filter(var_name != "(Intercept)") |>
    mutate(var_name = factor(var_name, levels = c("cat_age_coarse[30,40)", "cat_age_coarse[40,50)", "cat_age_coarse[50,60)",
                                                  "cat_age_coarse[60,70)", "cat_age_coarse70+",
                                                  "cat_raceNH Black", "cat_raceHispanic","cat_raceOther", "cat_bmi_coarseOverweight/Obese", "genderMale"),
                             labels = c("Age 30-39", "Age 40-49", "Age 50-59", "Age 60-69", "Age 70+", 
                                        "Non-Hispanic Black", "Hispanic", "Other race", "Overweight/obese BMI", "Male"))) |> 
    ggplot(aes(x = l, y = beta_hat)) +
    geom_ribbon(aes(ymin = lower_joint, ymax = upper_joint, fill = "Joint"), alpha = .25) +
    geom_ribbon(aes(ymin = lower_pw, ymax = upper_pw, fill = "Pointwise"), alpha = .5) +
    geom_line(linewidth = 1.1) +
    facet_wrap(.~var_name, nrow = 2) +
    scale_x_continuous(breaks = seq(120, 1440, 360), labels = c("02:00", "08:00", "14:00", "20:00")) +
    labs(x = "Time of Day", y = "Male minus Female", title = "Difference in Steps") +
    scale_y_continuous(breaks = seq(-10, 10, 2)) +
    geom_hline(aes(yintercept = 0), color = "#666666", linetype = "dashed", linewidth = 1.1) +
    scale_fill_manual(values = c("Joint" = "#72D9FFFF", "Pointwise" = "#3FA0FFFF"),
                      name = "Confidence Band Type")  +
    theme(legend.position = "bottom")


p_ac_supp =
  ac_coef |> 
    filter(var_name != "(Intercept)") |>
    mutate(var_name = factor(var_name, levels = c("cat_age_coarse[30,40)", "cat_age_coarse[40,50)", "cat_age_coarse[50,60)",
                                                  "cat_age_coarse[60,70)", "cat_age_coarse70+",
                                                  "cat_raceNH Black", "cat_raceHispanic","cat_raceOther", "cat_bmi_coarseOverweight/Obese", "genderMale"),
                             labels = c("Age 30-39", "Age 40-49", "Age 50-59", "Age 60-69", "Age 70+", 
                                        "Non-Hispanic Black", "Hispanic", "Other race", "Overweight/obese BMI", "Male"))) |> 
    ggplot(aes(x = l, y = beta_hat)) +
    geom_ribbon(aes(ymin = lower_joint, ymax = upper_joint, fill = "Joint"), alpha = .25) +
    geom_ribbon(aes(ymin = lower_pw, ymax = upper_pw, fill = "Pointwise"), alpha = .5) +
    geom_line(linewidth = 1.1) +
    facet_wrap(.~var_name, nrow = 2) +
    scale_x_continuous(breaks = seq(120, 1440, 360), labels = c("02:00", "08:00", "14:00", "20:00")) +
    labs(x = "Time of Day", y = "Male minus Female", title = "Difference in Activity Counts") +
    geom_hline(aes(yintercept = 0), color = "#666666", linetype = "dashed", linewidth = 1.1) +
    scale_fill_manual(values = c("Joint" = "#72D9FFFF", "Pointwise" = "#3FA0FFFF"),
                      name = "Confidence Band Type")  +
    theme(legend.position = "bottom")

png(here::here("figures", "fosr_res_supp.png"), width = 16, height = 18, units = "in", res = 350)
p_steps_supp / p_mims_supp / p_ac_supp + plot_layout(guides = "collect", axes = "collect") +plot_annotation(tag_levels = "A") & theme(legend.position = "bottom")
dev.off()

### combined figure: male minus female for steps, MIMS, and activity counts
png(here::here("figures", "fosr_res_all.png"), width = 15, height = 4.5, units = "in", res = 350)
p_steps + p_mims + p_ac + plot_layout(nrow = 1, guides = "collect", axes = "collect") + plot_annotation(tag_levels = "A") & theme(legend.position = "bottom")
dev.off()






### try with light, sed, mvpa -- exploratory, prob won't include


if (!file.exists(here::here("results", "models", "fosr_sed.rds")) || force ) {
  
  sed = read_rds(here::here("data", "sed_hour_valid_persub.rds")) |>
    select(starts_with("hhour"), gender, cat_age_coarse, cat_race, cat_bmi_coarse, psu, strata, wt_4yr) |> 
    filter(!is.na(cat_bmi_coarse)) |> 
    rename(weight = wt_4yr)
  
  sed_mat = sed |>
    dplyr::select(starts_with("hhour")) |>
    as.matrix()
  
  sed = sed |> 
    dplyr::select(-starts_with("hhour")) |>
    mutate(y_mat = sed_mat)
  
  model_fit_sed = svyfosr::svyfui(y_mat ~ gender + cat_age_coarse + cat_race + cat_bmi_coarse,
                                    data = sed,
                                    weights = weight,
                                    family = gaussian(),
                                    boot_type = "BRR",
                                    num_boots = 500,
                                    parallel = TRUE,
                                    # nknots_min = 20,
                                    # nknots_min_fpca = 35,
                                    n_cores = parallelly::availableCores() - 1,
                                    seed = 2213)
  
  write_rds(model_fit_sed, here::here("results", "models", "fosr_sed.rds"))
} else model_fit_sed = read_rds(here::here("results", "models", "fosr_sed.rds"))


if (!file.exists(here::here("results", "models", "fosr_light.rds")) || force ) {
  
  light = read_rds(here::here("data", "light_hour_valid_persub.rds")) |>
    select(starts_with("hhour"), gender, cat_age_coarse, cat_race, cat_bmi_coarse, psu, strata, wt_4yr) |> 
    filter(!is.na(cat_bmi_coarse)) |> 
    rename(weight = wt_4yr)
  
  light_mat = light |>
    dplyr::select(starts_with("hhour")) |>
    as.matrix()
  
  light = light |> 
    dplyr::select(-starts_with("hhour")) |>
    mutate(y_mat = light_mat)
  
  model_fit_light = svyfosr::svyfui(y_mat ~ gender + cat_age_coarse + cat_race + cat_bmi_coarse,
                                  data = light,
                                  weights = weight,
                                  family = gaussian(),
                                  boot_type = "BRR",
                                  num_boots = 500,
                                  parallel = TRUE,
                                  # nknots_min = 20,
                                  # nknots_min_fpca = 35,
                                  n_cores = parallelly::availableCores() - 1,
                                  seed = 2213)
  
  write_rds(model_fit_light, here::here("results", "models", "fosr_light.rds"))
} else model_fit_light = read_rds(here::here("results", "models", "fosr_light.rds"))

if (!file.exists(here::here("results", "models", "fosr_sed_sens.rds")) || force ) {
  
  sed = read_rds(here::here("data", "sed_hour_valid_persub_sens.rds")) |>
    select(starts_with("hhour"), gender, cat_age_coarse, cat_race, cat_bmi_coarse, psu, strata, wt_4yr) |> 
    filter(!is.na(cat_bmi_coarse)) |> 
    rename(weight = wt_4yr)
  
  sed_mat = sed |>
    dplyr::select(starts_with("hhour")) |>
    as.matrix()
  
  sed = sed |> 
    dplyr::select(-starts_with("hhour")) |>
    mutate(y_mat = sed_mat)
  
  model_fit_sed_sens = svyfosr::svyfui(y_mat ~ gender + cat_age_coarse + cat_race + cat_bmi_coarse,
                                  data = sed,
                                  weights = weight,
                                  family = gaussian(),
                                  boot_type = "BRR",
                                  num_boots = 500,
                                  parallel = TRUE,
                                  # nknots_min = 20,
                                  # nknots_min_fpca = 35,
                                  n_cores = parallelly::availableCores() - 1,
                                  seed = 2213)
  
  write_rds(model_fit_sed_sens, here::here("results", "models", "fosr_sed_sens.rds"))
} else model_fit_sed_sens = read_rds(here::here("results", "models", "fosr_sed_sens.rds"))



if (!file.exists(here::here("results", "models", "fosr_mvpa.rds")) || force ) {
  
  mvpa = read_rds(here::here("data", "mvpa_hour_valid_persub.rds")) |>
    select(starts_with("hhour"), gender, cat_age_coarse, cat_race, cat_bmi_coarse, psu, strata, wt_4yr) |> 
    filter(!is.na(cat_bmi_coarse)) |> 
    rename(weight = wt_4yr)
  
  mvpa_mat = mvpa |>
    dplyr::select(starts_with("hhour")) |>
    as.matrix()
  
  mvpa = mvpa |> 
    dplyr::select(-starts_with("hhour")) |>
    mutate(y_mat = mvpa_mat)
  
  model_fit_mvpa = svyfosr::svyfui(y_mat ~ gender + cat_age_coarse + cat_race + cat_bmi_coarse,
                                  data = mvpa,
                                  weights = weight,
                                  family = gaussian(),
                                  boot_type = "BRR",
                                  num_boots = 500,
                                  parallel = TRUE,
                                  # nknots_min = 20,
                                  # nknots_min_fpca = 35,
                                  n_cores = parallelly::availableCores() - 1,
                                  seed = 2213)
  
  write_rds(model_fit_mvpa, here::here("results", "models", "fosr_mvpa.rds"))
} else model_fit_mvpa = read_rds(here::here("results", "models", "fosr_mvpa.rds"))


plot(model_fit_sed)
plot(model_fit_sed_sens)
plot(model_fit_light)
plot(model_fit_mvpa)

sed_coef = model_fit_sed$tidy_df
sed_coef_sens = model_fit_sed_sens$tidy_df
light_coef = model_fit_light$tidy_df
mvpa_coef = model_fit_mvpa$tidy_df



p_sed =
  sed_coef |> 
  filter(var_name == "genderMale") |> 
  ggplot(aes(x = l, y = beta_hat )) +
  geom_ribbon(aes(ymin = lower_joint, ymax = upper_joint, fill = "Joint"), alpha = .25) +
  geom_ribbon(aes(ymin = lower_pw, ymax = upper_pw, fill = "Pointwise"), alpha = .5) +
  geom_line(linewidth = 1.1) +
  scale_x_continuous(breaks = seq(4, 48, 8), labels = c("02:00", "06:00", "10:00", "14:00", "18:00", "22:00")) +
  labs(x = "Time of Day", y = "Minutes: Male minus Female", title = "Difference in Sedentary Time") +
  scale_y_continuous(breaks = seq(-5, 5, .5)) +
  geom_hline(aes(yintercept = 0), color = "#666666", linetype = "dashed", linewidth = 1.1) +
  scale_fill_manual(values = c("Joint" = "#72D9FFFF", "Pointwise" = "#3FA0FFFF"),
                    name = "Confidence Band Type")  +
  theme(legend.position = "bottom")

p_sed_sens =
  sed_coef_sens |> 
  filter(var_name == "genderMale") |> 
  ggplot(aes(x = l, y = beta_hat)) +
  geom_ribbon(aes(ymin = lower_joint, ymax = upper_joint, fill = "Joint"), alpha = .25) +
  geom_ribbon(aes(ymin = lower_pw, ymax = upper_pw, fill = "Pointwise"), alpha = .5) +
  geom_line(linewidth = 1.1) +
  scale_x_continuous(breaks = seq(4, 48, 8), labels = c("02:00", "06:00", "10:00", "14:00", "18:00", "22:00")) +
  labs(x = "Time of Day", y = "Sedentary Time per Hour: Male minus Female", title = "Difference in Sedentary Time",
       subtitle = "Controlling for age, BMI, race/ethnicity") +
  scale_y_continuous(breaks = seq(-5, 5, .5)) +
  geom_hline(aes(yintercept = 0), color = "#666666", linetype = "dashed", linewidth = 1.1) +
  scale_fill_manual(values = c("Joint" = "#72D9FFFF", "Pointwise" = "#3FA0FFFF"),
                    name = "Confidence Band Type")  +
  theme(legend.position = "bottom")

p_light =
  light_coef |> 
  filter(var_name == "genderMale") |> 
  ggplot(aes(x = l, y = beta_hat)) +
  geom_ribbon(aes(ymin = lower_joint, ymax = upper_joint, fill = "Joint"), alpha = .25) +
  geom_ribbon(aes(ymin = lower_pw, ymax = upper_pw, fill = "Pointwise"), alpha = .5) +
  geom_line(linewidth = 1.1) +
  scale_x_continuous(breaks = seq(4, 48, 8), labels = c("02:00", "06:00", "10:00", "14:00", "18:00", "22:00")) +
  labs(x = "Time of Day", y = "Minutes: Male minus Female", title = "Difference in Light Time") +
  scale_y_continuous(breaks = seq(-5, 5, .5)) +
  geom_hline(aes(yintercept = 0), color = "#666666", linetype = "dashed", linewidth = 1.1) +
  scale_fill_manual(values = c("Joint" = "#72D9FFFF", "Pointwise" = "#3FA0FFFF"),
                    name = "Confidence Band Type")  +
  theme(legend.position = "bottom")


p_mvpa =
  mvpa_coef |> 
  filter(var_name == "genderMale") |> 
  ggplot(aes(x = l, y = beta_hat)) +
  geom_ribbon(aes(ymin = lower_joint, ymax = upper_joint, fill = "Joint"), alpha = .25) +
  geom_ribbon(aes(ymin = lower_pw, ymax = upper_pw, fill = "Pointwise"), alpha = .5) +
  geom_line(linewidth = 1.1) +
  scale_x_continuous(breaks = seq(4, 48, 8), labels = c("02:00", "06:00", "10:00", "14:00", "18:00", "22:00")) +
  labs(x = "Time of Day", y = "Minutes: Male minus Female", title = "Difference in Moderate-Vigorous Time") +
  scale_y_continuous(breaks = seq(-5, 5, .5)) +
  geom_hline(aes(yintercept = 0), color = "#666666", linetype = "dashed", linewidth = 1.1) +
  scale_fill_manual(values = c("Joint" = "#72D9FFFF", "Pointwise" = "#3FA0FFFF"),
                    name = "Confidence Band Type")  +
  theme(legend.position = "bottom")

p_sed
p_light
p_mvpa

p_sed + scale_y_continuous(limits = c(-.75, .5)) + p_sed_sens + scale_y_continuous(limits = c(-.75, .5))
p_sed + p_light + p_mvpa + plot_layout(guides = "collect") & theme(legend.position = "bottom")

plot(model_fit)
plot(model_fit_steps)

