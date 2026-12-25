library(tidyverse)
library(survey)
rm(list = ls())
# weights wt_4yr are the accelerometer-nonparticipation-adjusted weights (03_make_inclusion.R)
subj_sens = read_rds(here::here("results", "subj_df_include_sens.rds"))  # MODIFIED ActiNet labels (primary)
dir.create(here::here("tables"), showWarnings = FALSE)

# rescale outcomes so coefficients are in interpretable units
subj_sens = subj_sens |>
  mutate(steps = steps / 1000,              # thousands of steps per day
         nhanes_mims = nhanes_mims / 1000,  # thousands of MIMS per day
         ac = ac / 10000)                   # ten-thousands of activity counts per day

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
        "M2: + Age, BMI, race"        = "gender + cat_age_coarse + cat_bmi_coarse + cat_race",
        "M3: + Time in activity state" = "gender + cat_age_coarse + cat_bmi_coarse + cat_race + actinet_sed + actinet_light + actinet_mv")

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

# % of the unadjusted difference remaining
sex_tab |> group_by(outcome) |>
  mutate(pct_of_M1 = round(100 * estimate / estimate[model == names(rhs)[1]])) |>
  select(outcome, model, estimate, p.value, p_bonf, pct_of_M1) |> print(n = Inf)

kableExtra::kable(sex_wide, format = "latex", booktabs = TRUE,
                  caption = "Male minus female difference in daily activity, by model (Bonferroni-adjusted 95\\% CI, 9 tests)") |>
  writeLines(here::here("tables", "nested_sex_difference.tex"))

p_sex = sex_tab |>
  ggplot(aes(x = estimate, y = fct_rev(model), color = model)) +
  geom_vline(xintercept = 0, linetype = "dashed") +
  geom_point(size = 3) +
  geom_errorbarh(aes(xmin = conf.low, xmax = conf.high), height = 0, linewidth = 1.1) +
  facet_wrap(~outcome, scales = "free_x", nrow = 1) +
  scale_color_manual(values = c("#290AD8", "#3FA0FF", "#A50021")) +
  labs(x = "Male minus female (Bonferroni-adjusted 95% CI)", y = NULL, title = "Sex difference across nested models") +
  theme_light(base_size = 14) + theme(legend.position = "none")
png(here::here("figures", "nested_sex_coefs.png"), width = 14, height = 4, units = "in", res = 350)
print(p_sex)
dev.off()

# full coefficient tables (all covariates) for the supplement: written to tables/, not printed
for (y in names(outcomes)) {
  m1 = fit_one(y, rhs[[1]]); m2 = fit_one(y, rhs[[2]]); m3 = fit_one(y, rhs[[3]])
  stargazer::stargazer(m1, m2, m3, single.row = TRUE, digits = 2, ci = TRUE,
                       dep.var.labels = outcomes[[y]], column.labels = c("M1", "M2", "M3"),
                       model.numbers = FALSE, font.size = "small",
                       out = here::here("tables", paste0("nested_", y, ".tex")))
}

## ---------------------------------------------------------------------------
## 2. Interactions (to look at later)
## ---------------------------------------------------------------------------
## (a) joint Wald test for sex x age, M2 covariates
# only sex x age is tested (sex x BMI and sex x race left for reviewers)
covs = c(age = "cat_age_coarse")
adj_vars = c("cat_age_coarse", "cat_bmi_coarse", "cat_race")   # M2 covariates

int_tests = expand_grid(y = names(outcomes), k = names(covs)) |>
  mutate(p = map2_dbl(y, k, function(y, k) {
    f = paste("gender *", covs[[k]], "+", paste(setdiff(adj_vars, covs[[k]]), collapse = " + "))
    m = fit_one(y, f)
    as.numeric(regTermTest(m, as.formula(paste0("~gender:", covs[[k]])))$p)
  })) |>
  # family: 3 outcomes x 1 interaction = 3 tests
  mutate(outcome = outcomes[y], interaction = paste("sex x", k),
         p_bonf = pmin(p * length(outcomes) * length(covs), 1))
write_csv(int_tests |> select(outcome, interaction, p, p_bonf), here::here("tables", "interaction_tests.csv"))
int_tests |> select(outcome, interaction, p_bonf) |>
  pivot_wider(names_from = interaction, values_from = p_bonf) |> print(width = Inf)

## (b) sex difference within each age group (separate model per age group, M2 covariates minus age)
ages = sort(unique(as.character(subj_sens$cat_age_coarse)))
within_age = expand_grid(y = names(outcomes), age = ages) |>
  mutate(res = map2(y, age, function(y, a) {
    d = subset(svy_df, cat_age_coarse == a)
    m = svyglm(as.formula(paste(y, "~ gender + cat_bmi_coarse + cat_race")), design = d, family = gaussian())
    # family: 3 outcomes x number of age groups (18) tests
    broom::tidy(m) |> filter(term == "genderMale") |>
      add_bonf(k = length(outcomes) * length(ages), df = degf(d))
  })) |>
  unnest(res) |>
  mutate(outcome = factor(outcomes[y], levels = outcomes))
print(within_age |> select(outcome, age, estimate, conf.low, conf.high, p.value, p_bonf), n = Inf)
write_csv(within_age |> select(outcome, age, estimate, conf.low, conf.high, p.value, p_bonf),
          here::here("tables", "sex_diff_within_age.csv"))

pooled = sex_tab |> filter(model == names(rhs)[2]) |> select(outcome, pooled = estimate)
p_within = within_age |>
  left_join(pooled, by = "outcome") |>
  ggplot(aes(x = estimate, y = fct_rev(factor(age)))) +
  geom_vline(xintercept = 0, linetype = "dashed") +
  geom_vline(aes(xintercept = pooled), color = "#A50021") +
  geom_point(size = 2.5) +
  geom_errorbarh(aes(xmin = conf.low, xmax = conf.high), height = 0, linewidth = 1) +
  facet_wrap(~outcome, scales = "free_x", nrow = 1) +
  labs(x = "Male minus female (Bonferroni-adjusted 95% CI); red line = pooled estimate from M2", y = "Age",
       title = "Sex difference within age group") +
  theme_light(base_size = 14)
png(here::here("figures", "sex_diff_within_age.png"), width = 14, height = 5, units = "in", res = 350)
print(p_within)
dev.off()
