library(tidyverse)
library(svyfosr)
library(patchwork)
force = FALSE


if (!file.exists(here::here("results", "fosr_mims.rds")) || force ) {
  mims_sl = read_rds(here::here("data", "mims_1440_valid_persub.rds")) |>
    filter(age_in_years_at_screening >= 18) |> 
    mutate(cat_age = cut(age_in_years_at_screening, breaks = c(0, 17, 29, 39, 49, 59, 69, Inf),
                         labels = c("<18", "18-29", "30-39", "40-49", "50-59", "60-69", "70+"))) |> 
    mutate(weight = full_sample_2_year_mec_exam_weight / 2) |> 
    dplyr::select(starts_with("min"), weight, cat_age, SEQN, cat_bmi, strata, psu, cat_race, gender) |> 
    drop_na() |> 
    mutate(cat_bmi = case_when(
      cat_bmi %in% c("Underweight", "Normal") ~ "Underweight/Normal",
      cat_bmi %in% c("Overweight", "Obese") ~ "Overweight/Obese",
      .default = cat_bmi
    ),
    cat_age = 
      case_when(
        cat_age %in% c("[70,80)", "80+") ~ "70+",
        .default = cat_age
      ),
    cat_bmi = factor(cat_bmi, levels = c("Underweight/Normal", "Overweight/Obese")))
  
  
  mims_mat = mims_sl |>
    dplyr::select(starts_with("min")) |>
    as.matrix()
  
  mims_sl = mims_sl |> 
    dplyr::select(-starts_with("min")) |>
    mutate(y_mat = mims_mat)
  
  model_fit = svyfosr::svyfui(y_mat ~ gender + cat_age + cat_race + cat_bmi,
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
  
  write_rds(model_fit, here::here("results", "fosr_mims.rds"))
} else model_fit = read_rds(here::here("results", "fosr_mims.rds"))


if (!file.exists(here::here("results", "fosr_steps.rds")) || force ) {
  steps_sl = read_rds(here::here("data", "steps_1440_valid_persub.rds")) |>
    filter(age_in_years_at_screening >= 18) |> 
    mutate(cat_age = cut(age_in_years_at_screening, breaks = c(0, 17, 29, 39, 49, 59, 69, Inf),
                         labels = c("<18", "18-29", "30-39", "40-49", "50-59", "60-69", "70+"))) |> 
    mutate(weight = full_sample_2_year_mec_exam_weight / 2) |> 
    dplyr::select(starts_with("min"), weight, cat_age, SEQN, cat_bmi, strata, psu, cat_race, gender) |> 
    drop_na() |> 
    mutate(cat_bmi = case_when(
      cat_bmi %in% c("Underweight", "Normal") ~ "Underweight/Normal",
      cat_bmi %in% c("Overweight", "Obese") ~ "Overweight/Obese",
      .default = cat_bmi
    ),
    cat_age = 
      case_when(
        cat_age %in% c("[70,80)", "80+") ~ "70+",
        .default = cat_age
      ),
    cat_bmi = factor(cat_bmi, levels = c("Underweight/Normal", "Overweight/Obese")))
  
  
  steps_mat = steps_sl |>
    dplyr::select(starts_with("min")) |>
    as.matrix()
  
  steps_sl = steps_sl |> 
    dplyr::select(-starts_with("min")) |>
    mutate(y_mat = steps_mat)
  
  model_fit_steps = svyfosr::svyfui(y_mat ~ gender + cat_age + cat_race + cat_bmi,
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
  
  write_rds(model_fit_steps, here::here("results", "fosr_steps.rds"))
} else model_fit_steps = read_rds(here::here("results", "fosr_steps.rds"))


mims_coef = model_fit$tidy_df
steps_coef = model_fit_steps$tidy_df
# paletteer_d("colorBlindness::Blue2DarkRed12Steps")

p_mims =
  mims_coef |> 
  filter(var_name == "genderMale") |> 
  ggplot(aes(x = l, y = beta_hat)) +
  geom_ribbon(aes(ymin = lower_joint, ymax = upper_joint, fill = "Joint"), alpha = .25) +
  geom_ribbon(aes(ymin = lower_pw, ymax = upper_pw, fill = "Pointwise"), alpha = .5) +
  geom_line(linewidth = 1.1) +
  theme_light() +
  scale_x_continuous(breaks = seq(120, 1440, 240), labels = c("02:00", "06:00", "10:00", "14:00", "18:00", "22:00")) +
  labs(x = "Time of Day", y = "MIMS per Minute: Male minus Female", title = "Difference in MIMS",
       subtitle = "Controlling for age, BMI, and race/ethnicity") +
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
  theme_light() +
  scale_x_continuous(breaks = seq(120, 1440, 240), labels = c("02:00", "06:00", "10:00", "14:00", "18:00", "22:00")) +
  labs(x = "Time of Day", y = "Steps per Minute: Male minus Female", title = "Difference in Steps",
       subtitle = "Controlling for age, BMI, and race/ethnicity") +
  scale_y_continuous(breaks = seq(-2, 10, .5)) +
  geom_hline(aes(yintercept = 0), color = "#666666", linetype = "dashed", linewidth = 1.1) +
  scale_fill_manual(values = c("Joint" = "#72D9FFFF", "Pointwise" = "#3FA0FFFF"),
                    name = "Confidence Band Type")  +
  theme(legend.position = "bottom")

p_steps + p_mims + plot_layout(guides = "collect") & theme(legend.position = "bottom")

## show intercepts 

p_mims_int =
  mims_coef |> 
  filter(var_name == "(Intercept)") |> 
  ggplot(aes(x = l, y = beta_hat)) +
  geom_ribbon(aes(ymin = lower_joint, ymax = upper_joint, fill = "Joint"), alpha = .25) +
  geom_ribbon(aes(ymin = lower_pw, ymax = upper_pw, fill = "Pointwise"), alpha = .5) +
  geom_line(linewidth = 1.1) +
  theme_light() +
  scale_x_continuous(breaks = seq(120, 1440, 240), labels = c("02:00", "06:00", "10:00", "14:00", "18:00", "22:00")) +
  labs(x = "Time of Day", y = "MIMS per Minute", title = "Daily MIMS: Functional Intercept",
       subtitle = "Females, age 18-29, non-Hispanic white, underweight or normal BMI") +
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
  theme_light() +
  scale_x_continuous(breaks = seq(120, 1440, 240), labels = c("02:00", "06:00", "10:00", "14:00", "18:00", "22:00")) +
  labs(x = "Time of Day", y = "Steps per Minute", title = "Daily Steps: Functional Intercept",
       subtitle = "Females, age 18-29, non-Hispanic white, underweight or normal BMI") +
  scale_y_continuous(breaks = seq(-2, 12, 2)) +
  geom_hline(aes(yintercept = 0), color = "#666666", linetype = "dashed", linewidth = 1.1) +
  scale_fill_manual(values = c("Joint" = "#72D9FFFF", "Pointwise" = "#3FA0FFFF"),
                    name = "Confidence Band Type")  +
  theme(legend.position = "bottom")

png(here::here("figures", "fosr_res.png"), width = 12, height = 10, units = "in", res = 350)
p_mims + p_steps + p_mims_int + p_steps_int + plot_layout(guides = "collect", axes = "collect") + plot_annotation(tag_levels = "A") & theme(legend.position = "bottom")
dev.off()

## supplement fig 
p_mims =
  mims_coef |> 
  filter(var_name != "(Intercept)") |>
  mutate(var_name = factor(var_name, levels = c("cat_age30-39", "cat_age40-49", "cat_age50-59","cat_age60-69", "cat_age70+",
                                                  "cat_raceNH Black", "cat_raceHispanic","cat_raceOther", "cat_bmiOverweight/Obese", "genderMale"),,
                             labels = c("Age 30-39", "Age 40-49", "Age 50-59", "Age 60-69", "Age 70+", 
                                        "Non-Hispanic Black", "Hispanic", "Other race", "Overweight/obese BMI", "Male"))) |> 
  ggplot(aes(x = l, y = beta_hat)) +
  geom_ribbon(aes(ymin = lower_joint, ymax = upper_joint, fill = "Joint"), alpha = .25) +
  geom_ribbon(aes(ymin = lower_pw, ymax = upper_pw, fill = "Pointwise"), alpha = .5) +
  geom_line(linewidth = 1.1) +
  facet_wrap(.~var_name, nrow = 2) +
  theme_light() +
  scale_x_continuous(breaks = seq(120, 1440, 360), labels = c("02:00", "08:00", "14:00", "20:00")) +
  labs(x = "Time of Day", y = "MIMS per Minute: Male minus Female", title = "Difference in MIMS",
       subtitle = "Controlling for age, BMI, and race/ethnicity") +
  # scale_y_continuous(breaks = seq(-2, 1.5, .5)) +
  geom_hline(aes(yintercept = 0), color = "#666666", linetype = "dashed", linewidth = 1.1) +
  scale_fill_manual(values = c("Joint" = "#72D9FFFF", "Pointwise" = "#3FA0FFFF"),
                    name = "Confidence Band Type")  +
  theme(legend.position = "bottom")
  
p_steps =
  steps_coef |> 
    filter(var_name != "(Intercept)") |>
    mutate(var_name = factor(var_name, levels = c("cat_age30-39", "cat_age40-49", "cat_age50-59","cat_age60-69", "cat_age70+",
                                                  "cat_raceNH Black", "cat_raceHispanic","cat_raceOther", "cat_bmiOverweight/Obese", "genderMale"),,
                             labels = c("Age 30-39", "Age 40-49", "Age 50-59", "Age 60-69", "Age 70+", 
                                        "Non-Hispanic Black", "Hispanic", "Other race", "Overweight/obese BMI", "Male"))) |> 
    ggplot(aes(x = l, y = beta_hat)) +
    geom_ribbon(aes(ymin = lower_joint, ymax = upper_joint, fill = "Joint"), alpha = .25) +
    geom_ribbon(aes(ymin = lower_pw, ymax = upper_pw, fill = "Pointwise"), alpha = .5) +
    geom_line(linewidth = 1.1) +
    facet_wrap(.~var_name, nrow = 2) +
    theme_light() +
    scale_x_continuous(breaks = seq(120, 1440, 360), labels = c("02:00", "08:00", "14:00", "20:00")) +
    labs(x = "Time of Day", y = "Steps per Minute: Male minus Female", title = "Difference in Steps",
         subtitle = "Controlling for age, BMI, and race/ethnicity") +
    scale_y_continuous(breaks = seq(-2, 1.5, .5)) +
    geom_hline(aes(yintercept = 0), color = "#666666", linetype = "dashed", linewidth = 1.1) +
    scale_fill_manual(values = c("Joint" = "#72D9FFFF", "Pointwise" = "#3FA0FFFF"),
                      name = "Confidence Band Type")  +
    theme(legend.position = "bottom")

png(here::here("figures", "fosr_res_supp.png"), width = 16, height = 12, units = "in", res = 350)
p_steps / p_mims + plot_layout(guides = "collect", axes = "collect") +plot_annotation(tag_levels = "A") & theme(legend.position = "bottom")
dev.off()

### try with light, sed, mvpa -- exploratory, prob won't include


if (!file.exists(here::here("results", "fosr_sed.rds")) || force ) {
  
  sed = read_rds(here::here("data", "sed_hour_valid_persub.rds")) |>
    filter(age_in_years_at_screening >= 18) |> 
    mutate(cat_age = cut(age_in_years_at_screening, breaks = c(0, 17, 29, 39, 49, 59, 69, Inf),
                         labels = c("<18", "18-29", "30-39", "40-49", "50-59", "60-69", "70+"))) |> 
    mutate(weight = full_sample_2_year_mec_exam_weight / 2) |> 
    dplyr::select(starts_with("hour"), weight, cat_age, SEQN, cat_bmi, strata, psu, cat_race, gender) |> 
    drop_na() |> 
    mutate(cat_bmi = case_when(
      cat_bmi %in% c("Underweight", "Normal") ~ "Underweight/Normal",
      cat_bmi %in% c("Overweight", "Obese") ~ "Overweight/Obese",
      .default = cat_bmi
    ),
    cat_age = 
      case_when(
        cat_age %in% c("[70,80)", "80+") ~ "70+",
        .default = cat_age
      ),
    cat_bmi = factor(cat_bmi, levels = c("Underweight/Normal", "Overweight/Obese")))
  
  
  
  sed_mat = sed |>
    dplyr::select(starts_with("hour")) |>
    as.matrix()
  
  sed = sed |> 
    dplyr::select(-starts_with("hour")) |>
    mutate(y_mat = sed_mat)
  
  model_fit_sed = svyfosr::svyfui(y_mat ~ gender + cat_age + cat_race + cat_bmi,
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
  
  write_rds(model_fit_sed, here::here("results", "fosr_sed.rds"))
} else model_fit_sed = read_rds(here::here("results", "fosr_sed.rds"))


if (!file.exists(here::here("results", "fosr_light.rds")) || force ) {
  
  light = read_rds(here::here("data", "light_hour_valid_persub.rds")) |>
    filter(age_in_years_at_screening >= 18) |> 
    mutate(cat_age = cut(age_in_years_at_screening, breaks = c(0, 17, 29, 39, 49, 59, 69, Inf),
                         labels = c("<18", "18-29", "30-39", "40-49", "50-59", "60-69", "70+"))) |> 
    mutate(weight = full_sample_2_year_mec_exam_weight / 2) |> 
    dplyr::select(starts_with("hour"), weight, cat_age, SEQN, cat_bmi, strata, psu, cat_race, gender) |> 
    drop_na() |> 
    mutate(cat_bmi = case_when(
      cat_bmi %in% c("Underweight", "Normal") ~ "Underweight/Normal",
      cat_bmi %in% c("Overweight", "Obese") ~ "Overweight/Obese",
      .default = cat_bmi
    ),
    cat_age = 
      case_when(
        cat_age %in% c("[70,80)", "80+") ~ "70+",
        .default = cat_age
      ),
    cat_bmi = factor(cat_bmi, levels = c("Underweight/Normal", "Overweight/Obese")))
  
  
  
  light_mat = light |>
    dplyr::select(starts_with("hour")) |>
    as.matrix()
  
  light = light |> 
    dplyr::select(-starts_with("hour")) |>
    mutate(y_mat = light_mat)
  
  model_fit_light = svyfosr::svyfui(y_mat ~ gender + cat_age + cat_race + cat_bmi,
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
  
  write_rds(model_fit_light, here::here("results", "fosr_light.rds"))
} else model_fit_light = read_rds(here::here("results", "fosr_light.rds"))

if (!file.exists(here::here("results", "fosr_mvpa.rds")) || force ) {
  
  mvpa = read_rds(here::here("data", "mvpa_hour_valid_persub.rds")) |>
    filter(age_in_years_at_screening >= 18) |> 
    mutate(cat_age = cut(age_in_years_at_screening, breaks = c(0, 17, 29, 39, 49, 59, 69, Inf),
                         labels = c("<18", "18-29", "30-39", "40-49", "50-59", "60-69", "70+"))) |> 
    mutate(weight = full_sample_2_year_mec_exam_weight / 2) |> 
    dplyr::select(starts_with("hour"), weight, cat_age, SEQN, cat_bmi, strata, psu, cat_race, gender) |> 
    drop_na() |> 
    mutate(cat_bmi = case_when(
      cat_bmi %in% c("Underweight", "Normal") ~ "Underweight/Normal",
      cat_bmi %in% c("Overweight", "Obese") ~ "Overweight/Obese",
      .default = cat_bmi
    ),
    cat_age = 
      case_when(
        cat_age %in% c("[70,80)", "80+") ~ "70+",
        .default = cat_age
      ),
    cat_bmi = factor(cat_bmi, levels = c("Underweight/Normal", "Overweight/Obese")))
  
  
  
  mvpa_mat = mvpa |>
    dplyr::select(starts_with("hour")) |>
    as.matrix()
  
  mvpa = mvpa |> 
    dplyr::select(-starts_with("hour")) |>
    mutate(y_mat = mvpa_mat)
  
  model_fit_mvpa = svyfosr::svyfui(y_mat ~ gender + cat_age + cat_race + cat_bmi,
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
  
  write_rds(model_fit_mvpa, here::here("results", "fosr_mvpa.rds"))
} else model_fit_mvpa = read_rds(here::here("results", "fosr_mvpa.rds"))


plot(model_fit_sed)
plot(model_fit_light)
plot(model_fit_mvpa)

sed_coef = model_fit_sed$tidy_df
light_coef = model_fit_light$tidy_df
mvpa_coef = model_fit_mvpa$tidy_df



p_sed =
  sed_coef |> 
  filter(var_name == "genderMale") |> 
  ggplot(aes(x = l, y = beta_hat)) +
  geom_ribbon(aes(ymin = lower_joint, ymax = upper_joint, fill = "Joint"), alpha = .25) +
  geom_ribbon(aes(ymin = lower_pw, ymax = upper_pw, fill = "Pointwise"), alpha = .5) +
  geom_line(linewidth = 1.1) +
  theme_light() +
  scale_x_continuous(breaks = seq(2, 24, 4), labels = c("02:00", "06:00", "10:00", "14:00", "18:00", "22:00")) +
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
  theme_light() +
  scale_x_continuous(breaks = seq(2, 24, 4), labels = c("02:00", "06:00", "10:00", "14:00", "18:00", "22:00")) +
  labs(x = "Time of Day", y = "Light Time per Hour: Male minus Female", title = "Difference in Light Time",
       subtitle = "Controlling for age, BMI, race/ethnicity") +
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
  theme_light() +
  scale_x_continuous(breaks = seq(2, 24, 4), labels = c("02:00", "06:00", "10:00", "14:00", "18:00", "22:00")) +
  labs(x = "Time of Day", y = "MVPA Time per Hour: Male minus Female", title = "Difference in Moderate-Vigorous Time",
       subtitle = "Controlling for age, BMI, race/ethnicity") +
  scale_y_continuous(breaks = seq(-5, 5, .5)) +
  geom_hline(aes(yintercept = 0), color = "#666666", linetype = "dashed", linewidth = 1.1) +
  scale_fill_manual(values = c("Joint" = "#72D9FFFF", "Pointwise" = "#3FA0FFFF"),
                    name = "Confidence Band Type")  +
  theme(legend.position = "bottom")

p_sed
p_light
p_mvpa

p_sed + p_light + p_mvpa + plot_layout(guides = "collect") & theme(legend.position = "bottom")

plot(model_fit)
plot(model_fit_steps)

