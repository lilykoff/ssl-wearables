# library(MASS) 
# library(lme4)
# library(estimatr)
library(tidyverse)
library(survey)
subj = read_rds(here::here("results", "subj_df_include.rds"))
subj_sens = read_rds(here::here("results", "subj_df_include_sens.rds"))

# center covariates for interpretability 

svy_df = svydesign(data=subj, id=~masked_variance_pseudo_psu, strata=~masked_variance_pseudo_stratum,
                   weights=~wt_4yr, nest=TRUE)     

svy_df_sens = svydesign(data=subj_sens, id=~masked_variance_pseudo_psu, strata=~masked_variance_pseudo_stratum,
                   weights=~wt_4yr, nest=TRUE)     



run_svylm = function(outcome_var = "steps_sed", pred_var = "actinet_sed", df = svy_df) {
  type = if_else(grepl("steps", outcome_var), "steps", "mims")
  df$variables$rate = df$variables[[outcome_var]] / df$variables[[pred_var]]
  if(type == "steps") {
    form = as.formula(paste0("rate~", paste(c("cat_age_coarse", "cat_bmi_coarse", "cat_race", "gender", "steps"), collapse = "+")))
  } else {
    form = as.formula(paste0("rate~", paste(c("cat_age_coarse", "cat_bmi_coarse", "cat_race", "gender", "nhanes_mims"), collapse = "+")))
  }
  model = svyglm(formula = form, design = df, family = "gaussian")
  broom::tidy(model, conf.int = TRUE) |> 
    mutate(outcome = paste0(outcome_var, "_rate"))
}

ovs = c(paste0("steps_", c("sed", "light", "mv")),
              paste0("mims_", c("sed", "light", "mv")))
preds = rep(c(paste0("actinet_", c("sed", "light", "mv"))), 2)


results_lms_rate = map2_dfr(.x = ovs, .y = preds,
                            df = svy_df, 
                            .f = run_svylm)

results_lms_rate_sens = map2_dfr(.x = ovs, .y = preds,
                            df = svy_df_sens, 
                            .f = run_svylm)

results_lms_rate = 
  results_lms_rate |> 
  separate_wider_delim(outcome, delim = "_", names = c("type", "state", "xx")) |> 
  dplyr::select(-c("xx")) 


results_lms_rate_sens = 
  results_lms_rate_sens |> 
  separate_wider_delim(outcome, delim = "_", names = c("type", "state", "xx")) |> 
  dplyr::select(-c("xx")) 

  

results_lms_rate |> 
  filter(term == "genderMale") |> 
  mutate(outcome = factor(state, levels = c("sed", "light", "mv"),
                          labels = c("Sedentary", "Light", "Moderate-vigorous"))) |> 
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

results_lms_rate_sens |> 
  filter(term == "genderMale") |> 
  mutate(outcome = factor(state, levels = c("sed", "light", "mv"),
                          labels = c("Sedentary", "Light", "Moderate-vigorous"))) |> 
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

results_lms_rate |> 
  filter(term == "genderMale") |> 
  mutate(outcome = factor(state, levels = c("sed", "light", "mv"),
                          labels = c("Sedentary", "Light", "Moderate-vigorous")),
         type = factor(type, labels = c("MIMS", "Steps"))) |> 
  rowwise() |> 
  mutate(p_bonf = min(p.value * 6, 1),
         p_bonf = case_when(
           p_bonf < 0.001 ~ paste0("p", format.pval(p_bonf, digits = 2, eps = 0.001)),
           p_bonf >= 0.001 ~ paste0("p=", format.pval(p_bonf, digits = 2, eps = 0.001)),
           .default = NA_character_
         )) |> 
  ungroup() |> 
  ggplot(aes(y = outcome, color = type)) +
  geom_point(aes(x = estimate), size = 3) +
  geom_errorbar(aes(xmin = conf.low, xmax = conf.high), width = .15, linewidth = 1) +
  geom_vline(aes(xintercept = 0), linetype = "dashed") +
  labs(title = "Sex difference in steps and MIMS per minute, by activity state ", 
       y = "Activity State", x = "Difference per minute: male minus female") +
  scale_x_continuous(breaks = seq(-10, 10, 1)) +
  scale_color_manual(values = c("#A50021", "#290AD8"), name = "Variable", labels = c("MIMS", "Steps")) +
  theme_light(base_size = 14) +
  geom_text(aes(x = estimate, label = p_bonf), vjust = 1.4) +
  theme(legend.position = "none") +
  facet_wrap(type~., scales = "free_x", nrow = 2)

## create final table 

df_temp = 
  subj |> 
  mutate(sed_rate_steps = steps_sed / actinet_sed,
         light_rate_steps = steps_light / actinet_light,
         mv_rate_steps = steps_mv / actinet_mv,
         sed_rate_mims = mims_sed / actinet_sed,
         light_rate_mims = mims_light / actinet_light,
         mv_rate_mims = mims_mv / actinet_mv) |> 
  mutate(steps = steps/1000,
         nhanes_mims = nhanes_mims/1000) ## easier to interpret scaled by 1000

svy_df = svydesign(data=df_temp, id=~masked_variance_pseudo_psu, strata=~masked_variance_pseudo_stratum,
                   weights=~wt_4yr, nest=TRUE)     

m1 = svyglm(sed_rate_steps ~ gender + cat_age_coarse + cat_bmi_coarse + cat_race + steps,
            design = svy_df, family = gaussian())
m2 = svyglm(light_rate_steps ~ gender + cat_age_coarse + cat_bmi_coarse + cat_race + steps,
            design = svy_df, family = gaussian())
m3 = svyglm(mv_rate_steps ~ gender + cat_age_coarse + cat_bmi_coarse + cat_race +  steps,
            design = svy_df, family = gaussian())

m4 = svyglm(sed_rate_mims ~ gender +cat_age_coarse + cat_bmi_coarse + cat_race +  nhanes_mims,
            design = svy_df, family = gaussian())
m5 = svyglm(light_rate_mims ~ gender +cat_age_coarse + cat_bmi_coarse + cat_race +  nhanes_mims,
          design = svy_df, family = gaussian())
m6 = svyglm(mv_rate_mims ~ gender +cat_age_coarse + cat_bmi_coarse + cat_race +  nhanes_mims,
            design = svy_df, family = gaussian())

bonf_adj = function(x) (x * 6)

stargazer::stargazer(m4, m5, m6, m1, m2, m3, single.row = TRUE, digits = 1, report= "vc*", 
                     apply.p = bonf_adj,
                      font.size = "small",
                     covariate.labels = c("Male", 
                                          "Age 30-39", "Age 40-49", 
                                          "Age 50-59", "Age 60-69", "Age 70+", "BMI Overweight/Obese",  
                                          "Non-Hispanic Black", "Hispanic", "Other race", "MIMS (per 1000)",
                                          "Steps (per 1000)"))

### modified actinet -- report this! 
df_temp = 
  subj_sens |> 
  mutate(sed_rate_steps = steps_sed / actinet_sed,
         light_rate_steps = steps_light / actinet_light,
         mv_rate_steps = steps_mv / actinet_mv,
         sed_rate_mims = mims_sed / actinet_sed,
         light_rate_mims = mims_light / actinet_light,
         mv_rate_mims = mims_mv / actinet_mv) |> 
  mutate(steps = steps/1000,
         nhanes_mims = nhanes_mims/1000) ## easier to interpret scaled by 1000

svy_df = svydesign(data=df_temp, id=~masked_variance_pseudo_psu, strata=~masked_variance_pseudo_stratum,
                   weights=~wt_4yr, nest=TRUE)     

m1 = svyglm(sed_rate_steps ~ gender + cat_age_coarse + cat_bmi_coarse + cat_race + steps,
            design = svy_df, family = gaussian())
m2 = svyglm(light_rate_steps ~ gender + cat_age_coarse + cat_bmi_coarse + cat_race + steps,
            design = svy_df, family = gaussian())
m3 = svyglm(mv_rate_steps ~ gender + cat_age_coarse + cat_bmi_coarse + cat_race +  steps,
            design = svy_df, family = gaussian())

m4 = svyglm(sed_rate_mims ~ gender +cat_age_coarse + cat_bmi_coarse + cat_race +  nhanes_mims,
            design = svy_df, family = gaussian())
m5 = svyglm(light_rate_mims ~ gender +cat_age_coarse + cat_bmi_coarse + cat_race +  nhanes_mims,
            design = svy_df, family = gaussian())
m6 = svyglm(mv_rate_mims ~ gender +cat_age_coarse + cat_bmi_coarse + cat_race +  nhanes_mims,
            design = svy_df, family = gaussian())


stargazer::stargazer(m4, m5, m6, m1, m2, m3, single.row = TRUE, digits = 1, report= "vc*", 
                     apply.p = bonf_adj,
                     font.size = "small",
                     covariate.labels = c("Male", 
                                          "Age 30-39", "Age 40-49", 
                                          "Age 50-59", "Age 60-69", "Age 70+", "BMI Overweight/Obese",  
                                          "Non-Hispanic Black", "Hispanic", "Other race", "MIMS (per 1000)",
                                          "Steps (per 1000)"))
subj_sens |> 
  group_by(gender) |> 
  summarize(steps_mvpa = mean(steps_mv / actinet_mv, na.rm = TRUE))

subj_sens |> 
  group_by(gender) |> 
  summarize(mvpa = mean(actinet_mv)) |> 
  pivot_wider(names_from = gender, values_from = mvpa) |> 
  mutate(diff = Male - Female)

43.7 * 47.9

