## sensitivity analysis: add height (standing_height_cm) to the main models
## 1. linear regressions (m04), 2. decompositions (m07), 3. state regressions (m08)
## uses modified actinet (primary), same set up as the original scripts otherwise
library(tidyverse)
library(survey)
theme_set(theme_light(base_size = 14))
force = FALSE
rm(list = ls())
if(!dir.exists(here::here("results", "models"))) dir.create(here::here("results", "models"))

overall_table = function(x) {
  est <- unlist(x$overall)
  out <- data.frame(
    term = names(est),
    estimate = unname(est),
    pct_of_gap = 100 * unname(est) / x$gaps$gap
  )
  if (!is.null(x$bootstraps)) {
    bs <- x$bootstraps$overall
    bs$term <- rownames(bs)
    out <- merge(out, bs, by = "term", sort = FALSE)
  }
  gap_row <- data.frame(term = "gap", estimate = x$gaps$gap, pct_of_gap = 100)
  if (!is.null(x$bootstraps)) {
    g <- x$bootstraps$gaps["gap", ]
    gap_row <- cbind(gap_row, g)
  }
  rbind(gap_row, out)
}

#### read in data

subj_sens = read_rds(here::here("results", "subj_df_include_sens.rds"))


## height centered at the weighted mean and scaled so coefficients are per 10 cm
subj_h =
  subj_sens |>
  mutate(height_cent = (standing_height_cm -
                          weighted.mean(standing_height_cm, w = wt_4yr_norm, na.rm = TRUE)) / 10)

## how many are missing height? these drop out of every model below
nrow(subj_h)
sum(is.na(subj_h$standing_height_cm))
with(subj_h, table(gender, missing_height = is.na(standing_height_cm)))

###########
# 1. linear regressions
###########

## design built on everyone, svyglm drops rows w/ missing height
svy_h = svydesign(data=subj_h, id=~masked_variance_pseudo_psu, strata=~masked_variance_pseudo_stratum,
                  weights=~wt_4yr_norm, nest=TRUE)

model_steps_h = svyglm(steps ~ gender + cat_age_coarse + cat_race + cat_bmi_coarse + height_cent,
                       design = svy_h)
model_mims_h = svyglm(nhanes_mims ~ gender + cat_age_coarse + cat_race + cat_bmi_coarse + height_cent,
                      design = svy_h)

broom::tidy(model_steps_h, conf.int = TRUE)
broom::tidy(model_mims_h, conf.int = TRUE)

subj_h |> 
  ggplot(aes(x = standing_height_cm, fill = gender, color = gender)) +
  geom_density()

# write_rds(list(steps = model_steps_h, mims = model_mims_h),
#           here::here("results", "models", "linear_regs_height.rds"))

stargazer::stargazer(model_mims_h, model_steps_h, single.row = TRUE, digits = 1, ci = TRUE,
                     font.size = "small",
                     covariate.labels = c("Male",
                                          "Age 30-39", "Age 40-49",
                                          "Age 50-59", "Age 60-69", "Age 70+",
                                          "Non-Hispanic Black", "Hispanic", "Other race",
                                          "BMI Overweight/Obese", "Height (per 10 cm)"))


dir.create(here::here("tables"), showWarnings = FALSE)

# rescale outcomes so coefficients are in interpretable units
subj_sens = subj_sens |>
  mutate(steps = steps / 1000,              # thousands of steps per day
         nhanes_mims = nhanes_mims / 1000,  # thousands of MIMS per day
         ac = ac / 10000,
         height_cent = (standing_height_cm -
                                 weighted.mean(standing_height_cm, w = wt_4yr_norm, na.rm = TRUE)) / 10)
                     # ten-thousands of activity counts per day

svy_df = svydesign(data = subj_sens, id = ~masked_variance_pseudo_psu,
                   strata = ~masked_variance_pseudo_stratum,
                   weights = ~wt_4yr, nest = TRUE)

outcomes = c(steps = "Steps (x1000)", nhanes_mims = "MIMS (x1000)", ac = "Activity counts (x10,000)")
out_digits = c(steps = 2, nhanes_mims = 2, ac = 2)  # decimals shown in the compact table

## ---------------------------------------------------------------------------
## 1. Nested models: how much of the sex difference remains after adjustment?
##    M1 sex only | M2 + age, BMI, race | M3 + minutes in sedentary / light / MVPA
## ---------------------------------------------------------------------------
rhs = c("M1: Sex only"                = "gender",
        "M2: + Age, BMI, race"        = "gender + cat_age_coarse + cat_bmi_coarse + cat_race + height_cent",
        "M3: + Time in activity state" = "gender + cat_age_coarse + cat_bmi_coarse + cat_race + height_cent + actinet_sed + actinet_light + actinet_mv")

fit_one = function(y, f) svyglm(as.formula(paste(y, "~", f)), design = svy_df, family = gaussian())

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
                     add_bonf(k = length(outcomes) * length(rhs), df = degf(svy_df)))) |>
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


kableExtra::kable(sex_wide, format = "latex", booktabs = TRUE,
                  caption = "Male minus female difference in daily activity, by model (Bonferroni-adjusted 95\\% CI, 9 tests)") |>
  writeLines(here::here("tables", "nested_sex_difference_height.tex"))
