# library(MASS) 
# library(lme4)
# library(estimatr)
library(tidyverse)
library(survey)
# weights wt_4yr are the accelerometer-nonparticipation-adjusted weights (03_make_inclusion.R)
subj = read_rds(here::here("results", "subj_df_include.rds"))        # ORIGINAL ActiNet labels
subj_sens = read_rds(here::here("results", "subj_df_include_sens.rds"))  # MODIFIED ActiNet labels (primary)

# Should the rate models control for the person's total volume (steps / MIMS / AC / log AC)?
# Total volume is a mediator/"bad control" for a sex difference in state-specific rates; 
# set FALSE to drop it.
adjust_volume = FALSE   # your latest m08 edits dropped it from the exploratory models and the original-label table

# number of tests for the Bonferroni adjustment: 4 outcomes x 3 states 
bonf_k = 12

states = c("sed", "light", "mv")
# outcome prefix -> (volume variable in the data, per-minute-in-state numerator prefix)
outcome_info = tribble(
  ~type,    ~prefix,   ~volume,       ~label,
  "steps",  "steps_",  "steps",       "Steps",
  "mims",   "mims_",   "nhanes_mims", "MIMS",
  "ac",     "ac_",     "ac",          "Activity counts",
  "logac",  "logac_",  "log_ac",      "log10 activity counts"
)
type_colors = c("Steps" = "#290AD8", "MIMS" = "#A50021", 
                "Activity counts" = "#2E8B57", "log10 activity counts" = "#E69F00")

svy_df = svydesign(data=subj, id=~masked_variance_pseudo_psu, strata=~masked_variance_pseudo_stratum,
                   weights=~wt_4yr, nest=TRUE)     

svy_df_sens = svydesign(data=subj_sens, id=~masked_variance_pseudo_psu, strata=~masked_variance_pseudo_stratum,
                   weights=~wt_4yr, nest=TRUE)     


# outcome per minute in state = (state-specific total) / (minutes in state)
run_svylm = function(type = "steps", state = "sed", df = svy_df, adjust = adjust_volume) {
  info = outcome_info |> filter(type == !!type)
  outcome_var = paste0(info$prefix, state)
  pred_var = paste0("actinet_", state)
  df$variables$rate = df$variables[[outcome_var]] / df$variables[[pred_var]]
  rhs = c("cat_age_coarse", "cat_bmi_coarse", "cat_race", "gender", if (adjust) info$volume)
  model = svyglm(formula = as.formula(paste0("rate~", paste(rhs, collapse = "+"))), 
                 design = df, family = "gaussian")
  broom::tidy(model, conf.int = TRUE) |> 
    mutate(type = type, state = state)
}

grid = expand_grid(type = outcome_info$type, state = states)

results_lms_rate = pmap_dfr(grid, run_svylm, df = svy_df)
results_lms_rate_sens = pmap_dfr(grid, run_svylm, df = svy_df_sens)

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
    geom_errorbar(aes(xmin = conf.low, xmax = conf.high), width = .15, linewidth = 1) +
    geom_vline(aes(xintercept = 0), linetype = "dashed") +
    labs(title = "Sex difference per minute, by activity state", 
         y = "Activity State", x = "Difference per minute: male minus female") +
    scale_color_manual(values = type_colors) +
    theme_light(base_size = 14) +
    theme(legend.position = "none") +
    facet_wrap(type_lab ~ ., scales = "free_x", nrow = 4)
  if (bonf) p = p + geom_text(aes(x = estimate, label = p_bonf), vjust = 1.4)
  p
}
min_p = function(p) {
  p = pmin(p, 1)
  if_else(p < 0.001, paste0("p<0.001"), paste0("p=", format(round(p, 3), nsmall = 3)))
}

plot_state_diff(results_lms_rate)
plot_state_diff(results_lms_rate_sens)
plot_state_diff(results_lms_rate_sens, bonf = TRUE)

## ---- final tables ----
# volume variables are rescaled so coefficients are readable
scale_volumes = function(d) {
  d |> 
    mutate(steps = steps / 1000, nhanes_mims = nhanes_mims / 1000,   # per 1000 steps / MIMS
           ac = ac / 1e5,                                             # per 100,000 counts
           log_ac = log_ac / 1000)                                    # per 1000 (sum of log10 counts per day)
}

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
           mv_rate_ac = ac_mv / actinet_mv,
           sed_rate_logac = logac_sed / actinet_sed,      # mean log10(AC + 1) per minute in state
           light_rate_logac = logac_light / actinet_light,
           mv_rate_logac = logac_mv / actinet_mv) |> 
    scale_volumes()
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
    ac    = map(states, ~fit(paste0(.x, "_rate_ac"), "ac")),
    logac = map(states, ~fit(paste0(.x, "_rate_logac"), "log_ac"))
  )
}

bonf_adj = function(x) (x * bonf_k)

base_labels = c("Male", "Age 30-39", "Age 40-49", "Age 50-59", "Age 60-69", "Age 70+", 
                "BMI Overweight/Obese", "Non-Hispanic Black", "Hispanic", "Other race")
cov_labels = function(volume_label) c(base_labels, if (adjust_volume) volume_label)

### modified actinet -- report this! 
mods = fit_rate_models(subj_sens)

# MIMS (sed, light, mv) then steps (sed, light, mv)
stargazer::stargazer(mods$mims[[1]], mods$mims[[2]], mods$mims[[3]], 
                     mods$steps[[1]], mods$steps[[2]], mods$steps[[3]], 
                     single.row = TRUE, digits = 1, report= "vc*", apply.p = bonf_adj,
                     font.size = "small",
                     covariate.labels = cov_labels(c("MIMS (per 1000)", "Steps (per 1000)")))
# (stargazer lists covariates in order of first appearance: ..., nhanes_mims, steps)

# activity counts, log10 counts
stargazer::stargazer(mods$ac[[1]], mods$ac[[2]], mods$ac[[3]], 
                     mods$logac[[1]], mods$logac[[2]], mods$logac[[3]], 
                     single.row = TRUE, digits = 2, report= "vc*", apply.p = bonf_adj,
                     font.size = "small",
                     covariate.labels = cov_labels(c("Activity counts (per 100,000)", 
                                                     "log10 counts (per 1000)")))

### original actinet (sensitivity)
mods_orig = fit_rate_models(subj)

subj_sens |> 
  group_by(gender) |> 
  summarize(steps_mvpa = mean(steps_mv / actinet_mv, na.rm = TRUE),
            ac_mvpa = mean(ac_mv / actinet_mv, na.rm = TRUE),
            logac_mvpa = mean(logac_mv / actinet_mv, na.rm = TRUE))

subj_sens |> 
  group_by(gender) |> 
  summarize(mvpa = mean(actinet_mv)) |> 
  pivot_wider(names_from = gender, values_from = mvpa) |> 
  mutate(diff = Male - Female)
