## Sensitivity analysis: ORIGINAL ActiNet labels
## The primary analyses (mxx_nested_regressions.R, m08_state_regressions.R) use ActiNet modified
## (ActiNet sleep + NHANES wake -> sedentary; results/subj_df_include_sens.rds).
## Here the same models are refit with the original ActiNet labels (results/subj_df_include.rds).
## Light and MVPA time are identical under both labels; only sleep / sedentary differ.
## All tables are written to tables/ with the prefix "sens_actinet_orig_".
library(tidyverse)
library(survey)
rm(list = ls())
dir.create(here::here("tables"), showWarnings = FALSE)

# ORIGINAL ActiNet labels; weights wt_4yr are the accelerometer-nonparticipation-adjusted weights (03_make_inclusion.R)
subj = read_rds(here::here("results", "subj_df_include.rds"))

## ---------------------------------------------------------------------------
## 1. Nested regressions (same models as mxx_nested_regressions.R)
##    M1 sex only | M2 + age, BMI, race | M3 + minutes in sedentary / light / MVPA
## ---------------------------------------------------------------------------
subj_nest = subj |>
  mutate(steps = steps / 1000,              # thousands of steps per day
         nhanes_mims = nhanes_mims / 1000,  # thousands of MIMS per day
         ac = ac / 10000)                   # ten-thousands of activity counts per day

svy_nest = svydesign(data = subj_nest, id = ~masked_variance_pseudo_psu,
                     strata = ~masked_variance_pseudo_stratum, weights = ~wt_4yr, nest = TRUE)

outcomes = c(steps = "Steps (x1000)", nhanes_mims = "MIMS (x1000)", ac = "Activity counts (x10,000)")
out_digits = c(steps = 2, nhanes_mims = 2, ac = 2)

rhs = c("M1: Sex only"                 = "gender",
        "M2: + Age, BMI, race"         = "gender + cat_age_coarse + cat_bmi_coarse + cat_race",
        "M3: + Time in activity state" = "gender + cat_age_coarse + cat_bmi_coarse + cat_race + actinet_sed + actinet_light + actinet_mv")

fit_one = function(y, f) svyglm(as.formula(paste(y, "~", f)), design = svy_nest, family = gaussian())

# Bonferroni: p-values x k (capped at 1) and CIs at level 1 - 0.05/k, t quantile with the design df
add_bonf = function(res, k, df, alpha = 0.05) {
  res |> mutate(k = k,
                p_bonf = pmin(p.value * k, 1),
                conf.low  = estimate - qt(1 - alpha / (2 * k), df) * std.error,
                conf.high = estimate + qt(1 - alpha / (2 * k), df) * std.error)
}

sex_tab = expand_grid(y = names(outcomes), model = names(rhs)) |>
  mutate(fit = map2(y, model, ~fit_one(.x, rhs[[.y]])),
         # family: 3 outcomes x 3 models = 9 tests
         res = map(fit, ~broom::tidy(.x) |> filter(term == "genderMale") |>
                     add_bonf(k = length(outcomes) * length(rhs), df = degf(svy_nest)))) |>
  select(-fit) |>
  unnest(res) |>
  mutate(outcome = factor(outcomes[y], levels = outcomes),
         model = factor(model, levels = names(rhs)))

fmt = function(x, d) map2_chr(x, d, ~formatC(.x, format = "f", digits = .y, big.mark = ","))
sex_wide = sex_tab |>
  mutate(d = out_digits[y],
         cell = sprintf("%s (%s, %s)", fmt(estimate, d), fmt(conf.low, d), fmt(conf.high, d))) |>
  select(Outcome = outcome, model, cell) |>
  pivot_wider(names_from = model, values_from = cell)
print(sex_wide, width = Inf)

sex_tab |> group_by(outcome) |>
  mutate(pct_of_M1 = round(100 * estimate / estimate[model == names(rhs)[1]])) |>
  select(outcome, model, estimate, p.value, p_bonf, pct_of_M1) |> print(n = Inf)

kableExtra::kable(sex_wide, format = "latex", booktabs = TRUE,
                  caption = "Male minus female difference in daily activity, by model, original ActiNet labels (Bonferroni-adjusted 95\\% CI, 9 tests)") |>
  writeLines(here::here("tables", "sens_actinet_orig_nested_sex_difference.tex"))

# full coefficient tables
for (y in names(outcomes)) {
  m1 = fit_one(y, rhs[[1]]); m2 = fit_one(y, rhs[[2]]); m3 = fit_one(y, rhs[[3]])
  stargazer::stargazer(m1, m2, m3, single.row = TRUE, digits = 2, ci = TRUE,
                       dep.var.labels = outcomes[[y]], column.labels = c("M1", "M2", "M3"),
                       model.numbers = FALSE, font.size = "small",
                       out = here::here("tables", paste0("sens_actinet_orig_nested_", y, ".tex")))
}

## ---------------------------------------------------------------------------
## 2. Rate (state) regressions (same models as m08_state_regressions.R)
##    outcome per minute in state = (state-specific total) / (minutes in state)
## ---------------------------------------------------------------------------
adjust_volume = FALSE   # keep identical to m08_state_regressions.R
bonf_k = 9              # 3 outcomes (steps, MIMS, AC) x 3 states
bonf_adj = function(x) (x * bonf_k)
states = c("sed", "light", "mv")

rate_df = subj |>
  mutate(sed_rate_steps = steps_sed / actinet_sed,
         light_rate_steps = steps_light / actinet_light,
         mv_rate_steps = steps_mv / actinet_mv,
         sed_rate_mims = mims_sed / actinet_sed,
         light_rate_mims = mims_light / actinet_light,
         mv_rate_mims = mims_mv / actinet_mv,
         sed_rate_ac = ac_sed / actinet_sed,
         light_rate_ac = ac_light / actinet_light,
         mv_rate_ac = ac_mv / actinet_mv,
         steps = steps / 1000, nhanes_mims = nhanes_mims / 1000, ac = ac / 1e4)

svy_rate = svydesign(data = rate_df, id = ~masked_variance_pseudo_psu,
                     strata = ~masked_variance_pseudo_stratum, weights = ~wt_4yr, nest = TRUE)

fit_rate = function(y, vol) {
  rhs = paste(c("gender", "cat_age_coarse", "cat_bmi_coarse", "cat_race", if (adjust_volume) vol), collapse = " + ")
  svyglm(as.formula(paste(y, "~", rhs)), design = svy_rate, family = gaussian())
}
mods = list(
  steps = map(states, ~fit_rate(paste0(.x, "_rate_steps"), "steps")),
  mims  = map(states, ~fit_rate(paste0(.x, "_rate_mims"), "nhanes_mims")),
  ac    = map(states, ~fit_rate(paste0(.x, "_rate_ac"), "ac"))
)

base_labels = c("Male", "Age 30-39", "Age 40-49", "Age 50-59", "Age 60-69", "Age 70+",
                "BMI Overweight/Obese", "Non-Hispanic Black", "Hispanic", "Other race")
cov_labels = function(volume_label) c(base_labels, if (adjust_volume) volume_label)

# MIMS (sed, light, mv) then steps (sed, light, mv)

mods = fit_rate_models(subj_1d)

m1 = mods$mims[[1]]
m2 = mods$mims[[2]]
m3 = mods$mims[[3]]
m4 = mods$steps[[1]]
m5 = mods$steps[[2]]
m6 = mods$steps[[3]]

m7 = mods$ac[[1]]
m8 = mods$ac[[2]]
m9 = mods$ac[[3]]

# MIMS (sed, light, mv) then steps (sed, light, mv)
stargazer::stargazer(m1, m2, m3, m4, m5, m6,
                     single.row = TRUE, digits = 1, report= "vc*", apply.p = bonf_adj,
                     font.size = "small",
                     covariate.labels = cov_labels(c("MIMS (per 1000)", "Steps (per 1000)")),
                     out = here::here("tables", "sens_actinet_orig_state_rates_mims_steps.tex"))


# activity counts
stargazer::stargazer(m7, m8, m9, 
                     single.row = TRUE, digits = 2, report= "vc*", apply.p = bonf_adj,
                     font.size = "small",
                     covariate.labels = cov_labels("Activity counts (per 10,000)"),
                     out = here::here("tables", "sens_actinet_orig_state_rates_ac.tex"))


