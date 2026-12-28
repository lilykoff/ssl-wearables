## sensitivity analysis: add height (standing_height_cm) to the main models
## 1. linear regressions (m04), 3. state regressions (m08)
## uses modified actinet (primary), same set up as the original scripts otherwise
library(tidyverse)
library(survey)
rm(list = ls())
theme_set(theme_light(base_size = 14))
dir.create(here::here("tables"), showWarnings = FALSE)


#### read in data
subj_mod = read_rds(here::here("results", "subj_df_include_mod.rds"))


## height centered at the weighted mean and scaled so coefficients are per 10 cm
subj_h =
  subj_mod |>
  mutate(height_cent = (standing_height_cm -
                          weighted.mean(standing_height_cm, w = wt_4yr_norm, na.rm = TRUE)) / 10)

## how many are missing height? 
nrow(subj_h)
sum(is.na(subj_h$standing_height_cm))
with(subj_h, table(gender, missing_height = is.na(standing_height_cm)))
with(subj_h, table(missing_bmi = is.na(cat_bmi_coarse), missing_height = is.na(standing_height_cm)))

###########
# 1. linear regressions
###########

svy_h = svydesign(data=subj_h, id=~masked_variance_pseudo_psu, strata=~masked_variance_pseudo_stratum,
                  weights=~wt_4yr, nest=TRUE)

model_steps_h = svyglm(steps ~ gender + cat_age_coarse + cat_race + cat_bmi_coarse + height_cent,
                       design = svy_h)
model_mims_h = svyglm(nhanes_mims ~ gender + cat_age_coarse + cat_race + cat_bmi_coarse + height_cent,
                      design = svy_h)

broom::tidy(model_steps_h, conf.int = TRUE)
broom::tidy(model_mims_h, conf.int = TRUE)
group_by(cat_age, gender) |> 
  mutate(weight = wt_4yr / sum(wt_4yr)) |>  # normalize wts for density 
  ungroup() |>
  pivot_longer(cols = contains("actinet")) |> 
  filter(grepl("sleep|sed|light|mv", name) & !grepl("step", name)) |> 
  select(name, value, cat_age, gender, weight) |> 
  mutate(name = factor(name, levels = c("actinet_sleep", "actinet_sed", "actinet_light", "actinet_mv"),
                       labels = c("Sleep", "Sedentary", "Light", "Moderate-vigorous"))) |> 
  ggplot(aes(x = value, y= cat_age, fill = gender, color = gender)) +
  facet_wrap(.~name, nrow = 1, scales = "free_x") +
  geom_density_ridges(stat = "density", aes(height = after_stat(density), weight = weight),
                      bounds = c(0, Inf), alpha = 0.75) +
  scale_fill_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  scale_color_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  theme(legend.position = "bottom") +
  scale_x_continuous(breaks = seq(0, 1440, 120), labels = seq(0, 24, 2), name = "Hours Per Day") +
  labs(title = "Survey-Weighted Distributions of Mean Daily ActiNet Predictions by Age and Sex", y = "Age")

p_h = 
  subj_h |> 
  filter(!is.na(standing_height_cm)) |> 
  group_by(gender) |> 
  mutate(weight = wt_4yr / sum(wt_4yr)) |>  # normalize wts for density 
  ungroup() |> 
  ggplot(aes(x = standing_height_cm * 0.3937008, fill = gender, color = gender)) +
  # geom_density(alpha = 0.5) + 
  geom_density(stat = "density", aes(weight = weight), alpha = 0.5) +
  labs(x = "Height (ft)", y = "Density", title = "Survey-Weighted Density of Height by Sex") +
  scale_fill_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  scale_color_manual(values = c("#FFAD72FF","#264DFFFF"), name = "Sex") +
  theme(legend.position = "bottom") +
  scale_x_continuous(breaks = seq(54, 78, 3),
                     labels = seq(4.5, 6.5, 0.25))
  

png(here::here("figures", "height_by_sex.png"), width = 10, height = 6, units = "in", res = 350)
p_h
dev.off()

stargazer::stargazer(model_mims_h, model_steps_h, single.row = TRUE, digits = 1, ci = TRUE,
                     font.size = "small",
                     covariate.labels = c("Male",
                                          "Age 30-39", "Age 40-49",
                                          "Age 50-59", "Age 60-69", "Age 70+",
                                          "Non-Hispanic Black", "Hispanic", "Other race",
                                          "BMI Overweight/Obese", "Height (per 10 cm)"))
###########
# nested regressions 
##########
subj_mod = subj_mod |>
  mutate(steps = steps / 1000,              
         nhanes_mims = nhanes_mims / 1000,  
         ac = ac / 100000,
         height_cent = (standing_height_cm -
                          weighted.mean(standing_height_cm, w = wt_4yr_norm, na.rm = TRUE)) / 10)
svy_df = svydesign(data = subj_mod, id = ~masked_variance_pseudo_psu,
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
