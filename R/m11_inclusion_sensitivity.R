## sensitivity analysis: relax inclusion to >= 1 valid day (main = >= 3 valid days)
## adults only, same valid day definition (valid_day_key.rds), modified actinet only
## reruns: 1. linear regressions (m04), 2. twofold decompositions (m07), 3. state regressions (m08)
library(tidyverse)
library(survey)
theme_set(theme_light(base_size = 14))
force = FALSE

if(!dir.exists(here::here("results", "models"))) dir.create(here::here("results", "models"))



if (!file.exists(here::here("subj_df_include_sens_1d.rds")) || force) {
  use_reweight = TRUE
  source(here::here("R", "ac_helpers.R"))
  make_subj_incl = function(joined_summ, days_incl = 3) {
    d = joined_summ |> 
      filter(n_valid_days >= days_incl, age_in_years_at_screening >= 18) |> 
      mutate(cat_race =
               case_when(race_hispanic_origin == "Non-Hispanic White" ~ "NH White",
                         race_hispanic_origin == "Non-Hispanic Black" ~ "NH Black",
                         race_hispanic_origin %in% c("Other Hispanic", "Mexican American") ~ "Hispanic",
                         .default = "Other"),
             cat_race = factor(cat_race, levels = c("NH White", "NH Black", "Hispanic", "Other")),
             cat_age = factor(cat_age, levels = c("[18,30)", "[30,40)", "[40,50)", 
                                                  "[50,60)", "[60,70)", "[70,80)", "[80,Inf]"),
                              labels = c("[18,30)", "[30,40)", "[40,50)", 
                                         "[50,60)", "[60,70)", "[70,80)", "80+")),
             cat_age_coarse = case_when(
               cat_age %in% c("[70,80)", "80+") ~ "70+",
               .default = cat_age
             ),
             cat_bmi = factor(cat_bmi, levels = c("Underweight", "Normal", "Overweight", "Obese")), 
             cat_bmi_coarse = case_when(
               cat_bmi %in% c("Underweight", "Normal") ~ "Underweight/Normal",
               cat_bmi %in% c("Overweight", "Obese") ~ "Overweight/Obese",
               .default = cat_bmi
             ),
             cat_bmi_coarse = factor(cat_bmi_coarse, levels = c("Underweight/Normal", "Overweight/Obese")))
    
    # post-stratification for accelerometer non-participation: cycle x gender x race x age
    # relative to ALL MEC-examined adults in `covars`
    d = reweight_accel(d, full = covars)
    d |> 
      mutate(wt_4yr = if (use_reweight) wt_4yr_adj else wt_4yr_unadj,
             wt_4yr_norm = if (use_reweight) wt_4yr_adj_norm else wt_4yr_unadj_norm) |> 
      select(-wt_4yr_adj, -wt_4yr_adj_norm, -wt_2yr_unadj, -wt_2yr_adj)
  }
  
  source(here::here("R", "reweight_accel.R"))
  
  
  
  ###########
  # make inclusion df
  ###########
  
  covars = read_rds(here::here("data", "covariates_accel_mortality_df.rds")) |>
    select(SEQN, data_release_cycle, gender, age_in_years_at_screening, race_hispanic_origin,
           full_sample_2_year_mec_exam_weight, cat_bmi,
           contains("stratum"), contains("psu"), standing_height_cm) |>
    mutate(cat_age = cut(age_in_years_at_screening, breaks = c(0, 18, 30, 40, 50, 60, 70, 80, Inf),
                         include.lowest = TRUE, right = FALSE))
  
  summaries = read_csv(here::here("results", "nhanes_daily_summaries_actinet.csv.gz"),
                       col_types = cols(SEQN = col_character()))
  valid_key = read_rds(here::here("results", "valid_day_key.rds"))
  
  ac_daily = make_ac_daily(valid_key)
  
  
  ## valid days only 
  valid_sens =
    summaries |>
    inner_join(valid_key, by = join_by(SEQN, PAXDAYM)) |>
    select(SEQN, PAXDAYM, contains("v3"), contains("nhanes"), steps) |>
    rename_with(.cols = contains("v3"), ~sub("v3.*", "", .x)) |> 
    left_join(ac_daily)
  
  valid_summarized =
    valid_sens |>
    group_by(SEQN) |>
    summarize(across(-PAXDAYM, ~mean(.x, na.rm = TRUE)),
              n_valid_days = n(),
              .groups = "drop") |>
    mutate(across(.cols = everything(), ~if_else(is.nan(.x), NA, .x))) |> 
    left_join(covars, by = "SEQN")
  
  subj_1d = make_subj_incl(valid_summarized, days_incl = 1)
  
  write_rds(subj_1d, here::here("results", "subj_df_include_sens_1day.rds"))
  
} else subj_1d = read_rds(here::here("results", "subj_df_include_sens_1day.rds"))

## how many added vs main (>= 3 days)?
subj_main = read_rds(here::here("results", "subj_df_include_sens.rds"))
nrow(subj_main)
nrow(subj_1d)
nrow(subj_1d) - nrow(subj_main)
table(subj_1d$n_valid_days)
with(subj_1d, table(gender))

###########
# 0. table one 
##########


svy_1d = svydesign(data=subj_1d, id=~masked_variance_pseudo_psu, strata=~masked_variance_pseudo_stratum,
                   weights=~wt_4yr_norm, nest=TRUE)  

table1 = 
  svy_1d |> 
  tbl_svysummary(include = c(n_valid_days, gender, data_release_cycle, 
                             actinet_sleep, actinet_sed,  
                             actinet_light, actinet_mv, 
                             steps, nhanes_mims, ac, cat_age,
                             race_hispanic_origin, cat_bmi),
                 by = gender, 
                 statistic = list(all_continuous() ~ "{mean} ({sd})")) |> 
  kableExtra::kable(format = "latex", booktabs = TRUE) |> 
  kableExtra::kable_styling(latex_options = c("hold_position")) 

writeLines(as.character(table1), here::here("tables", "table1_1d.tex"))


###########
# 1. linear regressions
###########


rhs = "gender + cat_age_coarse + cat_race + cat_bmi_coarse"
fit_outcome = function(y) svyglm(as.formula(paste(y, "~", rhs)), design = svy_1d)

model_steps  = fit_outcome("steps")
model_mims   = fit_outcome("nhanes_mims")
model_ac     = fit_outcome("ac")

sterm_labels = c("genderMale" = "Male",
                "cat_age_coarse[30,40)" = "30-39",
                "cat_age_coarse[40,50)" = "40-49",
                "cat_age_coarse[50,60)" = "50-59",
                "cat_age_coarse[60,70)" = "60-69",
                "cat_age_coarse70+" = "70+",
                "cat_raceNH Black" = "NH Black",
                "cat_raceHispanic" = "Hispanic",
                "cat_raceOther" = "Other race",
                "cat_bmi_coarseOverweight/Obese" = "Overweight/Obese")


cov_labels = c("Male", 
               "Age 30-39", "Age 40-49", 
               "Age 50-59", "Age 60-69", "Age 70+", 
               "Non-Hispanic Black", "Hispanic", "Other race",
               "BMI Overweight/Obese")

stargazer::stargazer(model_mims, model_steps, model_ac, single.row = TRUE, digits = 1, ci = TRUE,
                     font.size = "small", dep.var.labels = c("MIMS", "Steps", "AC"), 
                     covariate.labels = cov_labels,
                     out = here::here("tables", "linear_regs_mims_steps_ac_1d.tex"))




# 3. state regressions
adjust_volume = FALSE   

# number of tests for the Bonferroni adjustment: 3 outcomes (steps, MIMS, AC) x 3 states 
bonf_k = 9
bonf_adj = function(x) (x * bonf_k)
states = c("sed", "light", "mv")
# outcome prefix -> (volume variable in the data, per-minute-in-state numerator prefix)
outcome_info = tribble(
  ~type,    ~prefix,   ~volume,       ~label,
  "steps",  "steps_",  "steps",       "Steps",
  "mims",   "mims_",   "nhanes_mims", "MIMS",
  "ac",     "ac_",     "ac",          "Activity counts"
)
  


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


results_lms_rate_sens = pmap_dfr(grid, run_svylm, df = svy_1d)

min_p = function(p) {
  p = pmin(p, 1)
  if_else(p < 0.001, paste0("p<0.001"), paste0("p=", format(round(p, 3), nsmall = 3)))
}


## ---- final tables ----
# volume variables are rescaled so coefficients are readable
scale_volumes = function(d) {
  d |> 
    mutate(steps = steps / 1000, nhanes_mims = nhanes_mims / 1000,   # per 1000 steps / MIMS
           ac = ac / 1e4)                                               # per 10,000 counts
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
           mv_rate_ac = ac_mv / actinet_mv) |> 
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
    ac    = map(states, ~fit(paste0(.x, "_rate_ac"), "ac"))
  )
}



base_labels = c("Male", "Age 30-39", "Age 40-49", "Age 50-59", "Age 60-69", "Age 70+", 
                "BMI Overweight/Obese", "Non-Hispanic Black", "Hispanic", "Other race")
cov_labels = function(volume_label) c(base_labels, if (adjust_volume) volume_label)

### modified actinet --primary  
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
                     out = here::here("tables", "state_rates_mims_steps_1d.tex"))
# (stargazer lists covariates in order of first appearance: ..., nhanes_mims, steps)

# activity counts
stargazer::stargazer(m7, m8, m9, 
                     single.row = TRUE, digits = 2, report= "vc*", apply.p = bonf_adj,
                     font.size = "small",
                     covariate.labels = cov_labels("Activity counts (per 10,000)"),
                     out = here::here("tables", "state_rates_ac_1d.tex"))


### nested regressions 
outcomes = c(steps = "Steps (x1000)", nhanes_mims = "MIMS (x1000)", ac = "Activity counts (x10,000)")
out_digits = c(steps = 2, nhanes_mims = 2, ac = 2)  # decimals shown in the compact table

## ---------------------------------------------------------------------------
## 1. Nested models: how much of the sex difference remains after adjustment?
##    M1 sex only | M2 + age, BMI, race | M3 + minutes in sedentary / light / MVPA
## ---------------------------------------------------------------------------
rhs = c("M1: Sex only"                = "gender",
        "M2: + Age, BMI, race"        = "gender + cat_age_coarse + cat_bmi_coarse + cat_race",
        "M3: + Time in activity state" = "gender + cat_age_coarse + cat_bmi_coarse + cat_race + actinet_sed + actinet_light + actinet_mv")

fit_one = function(y, f) svyglm(as.formula(paste(y, "~", f)), design = svy_1d, family = gaussian())

# Bonferroni: p-values x k (capped at 1) and CIs at level 1 - 0.05/k, t quantile with the design df.
# `k` is the number of tests in the family (stated at each use below).
add_bonf = function(res, k, df, alpha = 0.05) {
  res |> mutate(k = k,
                p_bonf = pmin(p.value * k, 1),
                conf.low  = estimate - qt(1 - alpha / (2 * k), df) * std.error,
                conf.high = estimate + qt(1 - alpha / (2 * k), df) * std.error)
}

# one row per outcome x model: the male-minus-female coefficient
sex_tab = expand_grid(y = names(outcomes), model = names(rhs)) |>
  mutate(fit = map2(y, model, ~fit_one(.x, rhs[[.y]])),
         # family: 3 outcomes x 3 models = 9 tests (Bonferroni CIs and p-values)
         res = map(fit, ~broom::tidy(.x) |> filter(term == "genderMale") |>
                     add_bonf(k = length(outcomes) * length(rhs), df = degf(svy_1d)))) |>
  select(-fit) |>
  unnest(res) |>
  mutate(outcome = factor(outcomes[y], levels = outcomes),
         model = factor(model, levels = names(rhs)))

# compact table: rows = outcome, columns = model, cell = estimate (95% CI)
# formatC() needs a single `digits`, so vectorize over it
fmt = function(x, d) map2_chr(x, d, ~formatC(.x, format = "f", digits = .y, big.mark = ","))
sex_wide = sex_tab |>
  mutate(d = out_digits[y],
         cell = sprintf("%s (%s, %s)", fmt(estimate, d), fmt(conf.low, d), fmt(conf.high, d))) |>
  select(Outcome = outcome, model, cell) |>
  pivot_wider(names_from = model, values_from = cell)
print(sex_wide, width = Inf)

# % of the unadjusted difference remaining
sex_tab |> group_by(outcome) |>
  mutate(pct_of_M1 = round(100 * estimate / estimate[model == names(rhs)[1]])) |>
  select(outcome, model, estimate, p.value, p_bonf, pct_of_M1) |> print(n = Inf)

kableExtra::kable(sex_wide, format = "latex", booktabs = TRUE,
                  caption = "Male minus female difference in daily activity, by model (Bonferroni-adjusted 95\\% CI, 9 tests)") |>
  writeLines(here::here("tables", "nested_sex_difference_1d.tex"))


