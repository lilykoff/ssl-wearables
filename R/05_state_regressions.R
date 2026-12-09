library(MASS) 
library(lme4)
library(estimatr)
library(tidyverse)


daily = read_rds(here::here("results", "daily_df_joined.rds"))
subj = read_rds(here::here("results", "subj_df_joined.rds"))

# filter to adults 
subj = subj |> 
  filter(n_valid_days >= 3, age_in_years_at_screening >= 18) |> 
  mutate(wt_4yr = full_sample_2_year_mec_exam_weight / 2) |> 
  mutate(willetts_other = willetts_mixed + willetts_cycling) 


# need to reweight accel ?? 
# adjust weights by # days contributed? 

svy_df = svydesign(data=subj, id=~masked_variance_pseudo_psu, strata=~masked_variance_pseudo_stratum,
                   weights=~wt_4yr, nest=TRUE)     

run_svylm = function(outcome_var = "steps_sed", pred_var = "walmsley_sed", df = svy_df, rate = FALSE) {
  if (!rate) {
    form = as.formula(paste0(outcome_var, "~", paste(c(pred_var, "age_in_years_at_screening", "body_mass_index_kg_m_2", "gender"), collapse = "+")))
    model = svyglm(formula = form, design = df, family = "gaussian")
    broom::tidy(model, conf.int = TRUE) |> 
      mutate(outcome = outcome_var,
             predictor = pred_var)
  } else {
    df$variables$rate = df$variables[[outcome_var]] / df$variables[[pred_var]]
    form = as.formula(paste0("rate~", paste(c("age_in_years_at_screening", "body_mass_index_kg_m_2", "gender"), collapse = "+")))
    model = svyglm(formula = form, design = df, family = "gaussian")
    broom::tidy(model, conf.int = TRUE) |> 
      mutate(outcome = paste0(outcome_var, "_rate"),
             predictor = NA_character_)
  }
}

ovs_walms = c(paste0("steps_", c("sed", "light", "mv")),
              paste0("mims_", c("sed", "light", "mv")))
preds_walms = rep(c(paste0("walmsley_", c("sed", "light", "mv"))), 2)

ovs_will = c(paste0("steps_", c("mixed", "sitstand", "vehicle", "walking")),
             paste0("mims_", c("mixed", "sitstand", "vehicle", "walk")))
preds_will = rep(c(paste0("willetts_", c("mixed", "sitstand", "vehicle", "walk"))), 2)


results_lms = map2_dfr(.x = c(ovs_walms, ovs_will), .y = c(preds_walms, preds_will),
                       df = svy_df, rate = FALSE,
                       .f = run_svylm)
results_lms_rate = map2_dfr(.x = c(ovs_walms, ovs_will), .y = c(preds_walms, preds_will),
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
  facet_wrap(cat ~ ., scales = "free_y", nrow = 2)


### inclue all days per person 
# LMEM 