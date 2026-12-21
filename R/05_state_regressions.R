# library(MASS) 
# library(lme4)
# library(estimatr)
library(tidyverse)
library(survey)
subj = read_rds(here::here("results", "subj_df_include.rds")) |> 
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
# adjust weights by # days contributed? 

svy_df = svydesign(data=subj, id=~masked_variance_pseudo_psu, strata=~masked_variance_pseudo_stratum,
                   weights=~wt_4yr, nest=TRUE)     

m1 = svyglm(steps ~ gender * (actinet_sed + actinet_light + actinet_mv) + cat_age + cat_bmi + cat_race, design = svy_df,
            family = gaussian())



summary(m1)

m2 = svyglm(nhanes_mims ~ gender * (actinet_sed + actinet_light + actinet_mv) + cat_age + cat_bmi + cat_race, design = svy_df,
            family = gaussian())



summary(m2)

stargazer::stargazer(m2, m1, ci = TRUE, single.row = TRUE, digits = 0, font.size = "small",
                     covariate.labels = c("Male", "Sedentary (min/day)", 
                                          "Light (min/day)", "MVPA (min/day)",
                                          "Age 30-39", "Age 40-49", 
                                          "Age 50-59", "Age 60-69", "Age 70+", "BMI Overweight/Obese",  
                                          "Non-Hispanic Black", "Hispanic", "Other race", "Male:Sedentary",
                                          "Male:Light", "Male:MVPA"))

# center covariates for interpretability (doesn't make sense to have zero time in range) 
subj = subj |> 
  mutate(light_cent = actinet_light - weighted.mean(actinet_light, na.rm = TRUE, weights = wt_4yr_norm),
         sed_cent = actinet_sed - weighted.mean(actinet_sed, na.rm = TRUE, weights = wt_4yr_norm),
         mv_cent = actinet_mv - weighted.mean(actinet_mv, na.rm = TRUE, weights = wt_4yr_norm))
# adjust weights by # days contributed? 

svy_df = svydesign(data=subj, id=~masked_variance_pseudo_psu, strata=~masked_variance_pseudo_stratum,
                   weights=~wt_4yr, nest=TRUE)     

m1 = svyglm(steps ~ gender * (sed_cent + light_cent + mv_cent) + cat_age + cat_bmi + cat_race, design = svy_df,
            family = gaussian())



summary(m1)

m2 = svyglm(nhanes_mims ~ gender * (sed_cent + light_cent + mv_cent) + cat_age + cat_bmi + cat_race, design = svy_df,
            family = gaussian())



summary(m2)

stargazer::stargazer(m2, m1, ci = TRUE, single.row = TRUE, digits = 0, font.size = "small",
                     covariate.labels = c("Male", "Sedentary (min/day)", 
                                          "Light (min/day)", "MVPA (min/day)",
                                          "Age 30-39", "Age 40-49", 
                                          "Age 50-59", "Age 60-69", "Age 70+", "BMI Overweight/Obese",  
                                          "Non-Hispanic Black", "Hispanic", "Other race", "Male:Sedentary",
                                          "Male:Light", "Male:MVPA"))


## look at how many MIMS each group accumulates during sedentary, light, MVPA 
mod = svyglm(mims_sed ~ gender + cat_age + cat_bmi + cat_race + nhanes_mims, design = svy_df, family = "gaussian")
broom::tidy(mod)

mod = svyglm(mims_light ~ gender + cat_age + cat_bmi + cat_race + nhanes_mims, design = svy_df, family = "gaussian")
broom::tidy(mod)

mod = svyglm(mims_mv ~ gender + cat_age + cat_bmi + cat_race + nhanes_mims, design = svy_df, family = "gaussian")
broom::tidy(mod)


run_svylm = function(outcome_var = "steps_sed", pred_var = "actinet_sed", df = svy_df, rate = FALSE) {
  if (!rate) {
    form = as.formula(paste0(outcome_var, "~", paste(c(pred_var, "cat_age", "cat_bmi", "cat_race", "gender"), collapse = "+")))
    model = svyglm(formula = form, design = df, family = "gaussian")
    broom::tidy(model, conf.int = TRUE) |> 
      mutate(outcome = outcome_var,
             predictor = pred_var)
  } else {
    df$variables$rate = df$variables[[outcome_var]] / df$variables[[pred_var]]
    form = as.formula(paste0("rate~", paste(c("cat_age", "cat_bmi", "cat_race", "gender"), collapse = "+")))
    model = svyglm(formula = form, design = df, family = "gaussian")
    broom::tidy(model, conf.int = TRUE) |> 
      mutate(outcome = paste0(outcome_var, "_rate"),
             predictor = NA_character_)
  }
}

ovs_walms = c(paste0("steps_", c("sed", "light", "mv")),
              paste0("mims_", c("sed", "light", "mv")))
preds_walms = rep(c(paste0("actinet_", c("sed", "light", "mv"))), 2)



results_lms = map2_dfr(.x = ovs_walms, .y = preds_walms,
                       df = svy_df, rate = FALSE,
                       .f = run_svylm)
results_lms_rate = map2_dfr(.x = ovs_walms, .y = preds_walms,
                            df = svy_df, rate = TRUE,
                            .f = run_svylm)
results_lms_rate = 
  results_lms_rate |> 
  separate_wider_delim(outcome, delim = "_", names = c("type", "state", "xx")) |> 
  dplyr::select(-c("xx")) |> 
  mutate(cat = if_else(state %in% c("sed", "light", "mv"), "Walmsley", "Willetts"))


results_lms_rate |> 
  filter(term == "genderMale") |> 
  mutate(outcome = factor(state, levels = c("sed", "light", "mv",
                                              "sitstand", "vehicle", "mixed", "walk", "walking"),
                          labels = c("Sedentary", "Light", "Moderate-vigorous", "Sit/stand", "Vehicle", "Mixed", "Walking", "Walking"))) |> 
  ggplot(aes(y = outcome, color = type)) +
  geom_point(aes(x = estimate)) +
  geom_errorbar(aes(xmin = conf.low, xmax = conf.high), width = .15) +
  geom_vline(aes(xintercept = 0), linetype = "dashed") +
  labs(title = "Sex difference in steps and MIMS per minute, by activity state ", 
       y = "Activity State", x = "Difference per minute: male minus female") +
  scale_x_continuous(breaks = seq(-10, 10, 1)) +
  facet_wrap(cat ~ ., scales = "free_y", nrow = 2) +
  scale_color_manual(values = c("#A50021", "#290AD8"), name = "Model", labels = c("MIMS", "Steps")) +
  theme(legend.position = "bottom") +
  theme_light() 

  

results_lms_rate |> 
  filter(term == "genderMale", cat == "Walmsley") |> 
  mutate(outcome = factor(state, levels = c("sed", "light", "mv",
                                            "sitstand", "vehicle", "mixed", "walk", "walking"),
                          labels = c("Sedentary", "Light", "Moderate-vigorous", "Sit/stand", "Vehicle", "Mixed", "Walking", "Walking"))) |> 
  ggplot(aes(y = outcome, color = type)) +
  geom_point(aes(x = estimate), size = 3) +
  geom_errorbar(aes(xmin = conf.low, xmax = conf.high), width = .15, linewidth = 1) +
  geom_vline(aes(xintercept = 0), linetype = "dashed") +
  labs(title = "Sex difference in steps and MIMS per minute, by activity state ", 
       y = "Activity State", x = "Difference per minute: male minus female") +
  scale_x_continuous(breaks = seq(-10, 10, 1)) +
  scale_color_manual(values = c("#A50021", "#290AD8"), name = "Variable", labels = c("MIMS", "Steps")) +
  theme_light(base_size = 14) +
  theme(legend.position = "none") +
  facet_wrap(type~., scales = "free_x", nrow = 2)


