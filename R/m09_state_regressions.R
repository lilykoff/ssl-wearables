# library(MASS) 
# library(lme4)
# library(estimatr)
library(tidyverse)
library(survey)
rm(list = ls())
theme_set(theme_light(base_size = 14))
dir.create(here::here("tables"), showWarnings = FALSE)
# ActiNet MODIFIED labels (primary). The original-ActiNet moditivity analysis is in m12_moditivity_actinet_original.R
subj_mod = read_rds(here::here("results", "subj_df_include_mod.rds"))


min_p = function(p) {
  p = pmin(p, 1)
  if_else(p < 0.001, paste0("p<0.001"), paste0("p=", format(round(p, 3), nsmall = 3)))
}
# Should the rate models control for the person's total volume (steps / MIMS / AC)?
# set FALSE to drop it.
adjust_volume = FALSE   



states = c("sed", "light", "mv")
# outcome prefix -> (volume variable in the data, per-minute-in-state numerator prefix)
outcome_info = tribble(
  ~type,    ~prefix,   ~volume,       ~label,
  "steps",  "steps_",  "steps",       "Steps",
  "mims",   "mims_",   "nhanes_mims", "MIMS",
  "ac",     "ac_",     "ac",          "Activity Counts"
)
# change colors 
paletteer_d("colorBlindness::SteppedSequential5Steps")
paletteer_d("colorBlindness::paletteMartin")


type_colors = c("Steps" = "#DB6D00FF", "MIMS" = "#006DDBFF", 
                "Activity Counts" = "#490092FF")

svy_df_mod = svydesign(data=subj_mod, id=~masked_variance_pseudo_psu, strata=~masked_variance_pseudo_stratum,
                   weights=~wt_4yr, nest=TRUE)     

# outcome per minute in state = (state-specific total) / (minutes in state)
run_svylm = function(type = "steps", state = "sed", df = svy_df_mod, adjust = adjust_volume,
                     k = 1, alpha = .05) {
  info = outcome_info |> filter(type == !!type)
  outcome_var = paste0(info$prefix, state)
  pred_var = paste0("actinet_", state)
  df$variables$rate = df$variables[[outcome_var]] / df$variables[[pred_var]]
  rhs = c("cat_age_coarse", "cat_bmi_coarse", "cat_race", "gender", if (adjust) info$volume)
  model = svyglm(formula = as.formula(paste0("rate~", paste(rhs, collapse = "+"))), 
                 design = df, family = "gaussian")
  deg_f = degf(df)
  broom::tidy(model, conf.int = TRUE) |> 
    mutate(conf.low_bonf = estimate - qt(1 - alpha / (2 * k), deg_f) * std.error,
           conf.high_bonf = estimate + qt(1 - alpha / (2 * k), deg_f) * std.error,
           p_bonf = min_p(p.value * k),
           type = type, 
           state = state)
}

grid = expand_grid(type = outcome_info$type, state = states)

results_lms_rate_mod = pmap_dfr(grid, run_svylm, df = svy_df_mod, k = 9)

plot_state_diff = function(res, bonf = FALSE) {
  d = res |> 
    filter(term == "genderMale") |> 
    mutate(outcome = factor(state, levels = states, labels = c("Sedentary", "Light", "Moderate-vigorous")),
           type_lab = factor(outcome_info$label[match(type, outcome_info$type)], levels = outcome_info$label))
  if (bonf) {
    d = d |> mutate(p_bonf = min_p(p.value * bonf_k))
  }
  p = d |> 
    ggplot(aes(y = outcome, color = type_lab)) +
    geom_point(aes(x = estimate), size = 3) +
    geom_errorbar(aes(xmin = conf.low, xmax = conf.high), width = .0, linewidth = 1.1) +
    geom_vline(aes(xintercept = 0), linetype = "dashed") +
    labs(title = "Sex difference per minute, by activity state", 
         y = "Activity State", x = "Difference per minute: male minus female") +
    scale_color_manual(values = type_colors) +
    theme(legend.position = "none") +
    facet_wrap(type_lab ~ ., scales = "free_x", nrow = 3)
  # if (bonf) p = p + geom_text(aes(x = estimate, label = p_bonf), vjust = 1.4)
  p
}



plot_state_diff(results_lms_rate_mod, bonf = TRUE)

## ---- final tables ----

make_rate_df = function(d) {
  d |> 
    mutate(sed_rate_steps = steps_sed / actinet_sed,
           light_rate_steps = steps_light / actinet_light,
           mv_rate_steps = steps_mv / actinet_mv,
           sed_rate_mims = mims_sed / actinet_sed,
           light_rate_mims = mims_light / actinet_light,
           mv_rate_mims = mims_mv / actinet_mv,
           sed_rate_ac = ac_sed / actinet_sed,
           light_rate_ac = ac_light / actinet_light,
           mv_rate_ac = ac_mv / actinet_mv) 
}

fit_rate_models = function(d, adjust = adjust_volume) {
  des = svydesign(data = make_rate_df(d), id=~masked_variance_pseudo_psu, 
                  strata=~masked_variance_pseudo_stratum, weights=~wt_4yr, nest=TRUE)
  fit = function(y, vol) {
    rhs = paste(c("gender", "cat_age_coarse", "cat_bmi_coarse", "cat_race", if (adjust) vol), collapse = " + ")
    svyglm(as.formula(paste(y, "~", rhs)), design = des, family = gaussian())
  }
  list(
    steps = map(states, ~fit(paste0(.x, "_rate_steps"), "steps")),
    mims  = map(states, ~fit(paste0(.x, "_rate_mims"), "nhanes_mims")),
    ac    = map(states, ~fit(paste0(.x, "_rate_ac"), "ac"))
  )
}



base_labels = c("Male", "Age 30-39", "Age 40-49", "Age 50-59", "Age 60-69", "Age 70+", 
                "BMI Overweight/Obese", "Non-Hispanic Black", "Hispanic", "Other race")
cov_labels = function(volume_label) c(base_labels, if (adjust_volume) volume_label)

### ActiNet modified (primary)
mods = fit_rate_models(subj_mod)

m1 = mods$mims[[1]]
m2 = mods$mims[[2]]
m3 = mods$mims[[3]]
m4 = mods$steps[[1]]
m5 = mods$steps[[2]]
m6 = mods$steps[[3]]

m7 = mods$ac[[1]]
m8 = mods$ac[[2]]
m9 = mods$ac[[3]]

bonf_k = 9
bonf_adj = function(x) (x * bonf_k)


stargazer::stargazer(m4, m5, m6, m1, m2, m3, m7, m8, m9,
                     single.row = TRUE, digits = 1, report= "vc*", apply.p = bonf_adj,
                     font.size = "small",
                     dep.var.labels.include = FALSE,
                     column.labels = c("Steps (sed)", "Steps (light)", "Steps (MVPA)", "MIMS (sed)", "MIMS (light)", "MIMS (MVPA)", 
                                       "AC (sed)", "AC (light)", "AC (MVPA)"),
                     # covariate.labels = cov_labels(c("Steps", "MIMS", "Activity Counts")),
                     out = here::here("tables", "state_rates_steps_mims_ac.tex"))

# MIMS (sed, light, mv) then steps (sed, light, mv)
# stargazer::stargazer(m1, m2, m3, m4, m5, m6,
#                      single.row = TRUE, digits = 1, report= "vc*", apply.p = bonf_adj,
#                      font.size = "small",
#                      covariate.labels = cov_labels(c("MIMS (per 1000)", "Steps (per 1000)")),
#                      out = here::here("tables", "state_rates_mims_steps.tex"))
# (stargazer lists covariates in order of first appearance: ..., nhanes_mims, steps)

## numbers for table 
subj_mod |> 
  group_by(gender) |> 
  summarize(steps_mvpa = mean(steps_mv / actinet_mv, na.rm = TRUE),
            ac_mvpa = mean(ac_mv / actinet_mv, na.rm = TRUE))

subj_mod |> 
  group_by(gender) |> 
  summarize(mvpa = mean(actinet_mv)) |> 
  pivot_wider(names_from = gender, values_from = mvpa) |> 
  mutate(diff = Male - Female)
