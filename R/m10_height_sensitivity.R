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

###########
# 2. decompositions
###########

# comparison is male minus female
df_decomp =
  subj_h |>
  mutate(male = gender == "Male",
         light_cent = actinet_light - weighted.mean(actinet_light, na.rm = TRUE, w = wt_4yr_norm),
         sed_cent = actinet_sed - weighted.mean(actinet_sed, na.rm = TRUE, w = wt_4yr_norm),
         mv_cent = actinet_mv - weighted.mean(actinet_mv, na.rm = TRUE, w = wt_4yr_norm)) |>
  dplyr::select(steps, male, nhanes_mims, cat_race, contains("cent"),
                cat_age_coarse, cat_bmi_coarse, actinet_light, actinet_sed, actinet_mv,
                weight = wt_4yr,
                psu = masked_variance_pseudo_psu,
                strata = masked_variance_pseudo_stratum) |>
  drop_na() ## complete cases so N is explicit
nrow(df_decomp)

if (!file.exists(here::here("results", "models", "twofold_steps_height.rds")) || force) {
  set.seed(2213)
  twofold_steps_h = OaxacaBlinder::OaxacaBlinderDecomp(
    steps ~ cat_age_coarse + cat_bmi_coarse + cat_race + height_cent + sed_cent + light_cent + mv_cent | male,
    data = df_decomp,
    weights = "weight",
    bootstrap_method = "brr_random",
    strata = "strata",
    viewpoint_group = FALSE, # meaning viewpoint group is female
    psu = "psu",
    type = "twofold",
    pooled = "jann",
    baseline_invariant = TRUE,
    n_bootstraps = 500
  )
  write_rds(twofold_steps_h, here::here("results", "models", "twofold_steps_height.rds"))
} else twofold_steps_h = read_rds(here::here("results", "models", "twofold_steps_height.rds"))

if (!file.exists(here::here("results", "models", "twofold_mims_height.rds")) || force) {
  set.seed(2213)
  twofold_mims_h = OaxacaBlinder::OaxacaBlinderDecomp(
    nhanes_mims ~ cat_age_coarse + cat_bmi_coarse + cat_race + height_cent + sed_cent + light_cent + mv_cent | male,
    data = df_decomp,
    weights = "weight",
    bootstrap_method = "brr_random",
    strata = "strata",
    viewpoint_group = FALSE, # meaning viewpoint group is female
    psu = "psu",
    type = "twofold",
    pooled = "jann",
    baseline_invariant = TRUE,
    n_bootstraps = 500
  )
  write_rds(twofold_mims_h, here::here("results", "models", "twofold_mims_height.rds"))
} else twofold_mims_h = read_rds(here::here("results", "models", "twofold_mims_height.rds"))

summary(twofold_steps_h)
summary(twofold_mims_h)
coef(twofold_mims_h, ci = TRUE)
coef(twofold_steps_h, ci = TRUE)
## twofold table
t1 = overall_table(twofold_steps_h) |>
  select(term, estimate, pct_of_gap, lb = `2.5%`, ub = `97.5%`) |>
  filter(!term %in% c("unexplained_a", "unexplained_b")) |>
  mutate(across(c(estimate, lb, ub), ~round(.x, 0)),
         across(c(pct_of_gap), ~round(.x, 1))) |>
  mutate(type = "Steps")
rownames(t1) <- NULL

t2 = overall_table(twofold_mims_h) |>
  select(term, estimate, pct_of_gap, lb = `2.5%`, ub = `97.5%`) |>
  filter(!term %in% c("unexplained_a", "unexplained_b")) |>
  mutate(across(c(estimate, lb, ub), ~round(.x, 0)),
         across(c(pct_of_gap), ~round(.x, 1))) |>
  mutate(type = "MIMS")
rownames(t2) <- NULL

bind_rows(t1, t2) |>
  mutate(ci = glue::glue("({lb}, {ub})")) |>
  select(type, term, estimate, ci, pct_of_gap) |>
  kableExtra::kable(format = "latex", booktabs = TRUE)


###########
# 3. state regressions
###########

df_temp =
  subj_h |>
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

m1 = svyglm(sed_rate_steps ~ gender + cat_age_coarse + cat_bmi_coarse + cat_race + height_cent + steps,
            design = svy_df, family = gaussian())
m2 = svyglm(light_rate_steps ~ gender + cat_age_coarse + cat_bmi_coarse + cat_race + height_cent + steps,
            design = svy_df, family = gaussian())
m3 = svyglm(mv_rate_steps ~ gender + cat_age_coarse + cat_bmi_coarse + cat_race + height_cent + steps,
            design = svy_df, family = gaussian())

m4 = svyglm(sed_rate_mims ~ gender + cat_age_coarse + cat_bmi_coarse + cat_race + height_cent + nhanes_mims,
            design = svy_df, family = gaussian())
m5 = svyglm(light_rate_mims ~ gender + cat_age_coarse + cat_bmi_coarse + cat_race + height_cent + nhanes_mims,
            design = svy_df, family = gaussian())
m6 = svyglm(mv_rate_mims ~ gender + cat_age_coarse + cat_bmi_coarse + cat_race + height_cent + nhanes_mims,
            design = svy_df, family = gaussian())

# write_rds(list(sed_steps = m1, light_steps = m2, mv_steps = m3,
#                sed_mims = m4, light_mims = m5, mv_mims = m6),
#           here::here("results", "models", "state_regs_height.rds"))

bonf_adj = function(x) (x * 6)

stargazer::stargazer(m4, m5, m6, m1, m2, m3, single.row = TRUE, digits = 1, report= "vc*",
                     apply.p = bonf_adj,
                     font.size = "small",
                     covariate.labels = c("Male",
                                          "Age 30-39", "Age 40-49",
                                          "Age 50-59", "Age 60-69", "Age 70+", "BMI Overweight/Obese",
                                          "Non-Hispanic Black", "Hispanic", "Other race",
                                          "Height (per 10 cm)", "Total MIMS",
                                          "Total Steps"))

###########
# 4. fosr, MIMS and steps (male minus female, adjusted for height)
###########
library(svyfosr)
library(patchwork)

## height_cent is the same variable as above (weighted mean centered, per 10 cm), joined by SEQN
height_key = subj_h |> dplyr::select(SEQN, height_cent)

if (!file.exists(here::here("results", "models", "fosr_mims_height.rds")) || force ) {
  mims_sl = read_rds(here::here("data", "mims_1440_valid_persub.rds")) |>
    left_join(height_key, by = "SEQN") |>
    select(starts_with("min"), gender, cat_age_coarse, cat_race, cat_bmi_coarse, height_cent,
           psu, strata, wt_4yr) |>
    filter(!is.na(cat_bmi_coarse), !is.na(height_cent))

  mims_mat = mims_sl |>
    dplyr::select(starts_with("min")) |>
    as.matrix()

  mims_sl = mims_sl |>
    dplyr::select(-starts_with("min")) |>
    mutate(y_mat = mims_mat) |>
    rename(weight = wt_4yr) |>
    select(y_mat, gender, cat_age_coarse, cat_race, cat_bmi_coarse, height_cent,
           psu, strata, weight) 

  model_fit_mims_h = svyfosr::svyfui(y_mat ~ gender + cat_age_coarse + cat_race + cat_bmi_coarse + height_cent,
                                     data = mims_sl,
                                     weights = weight,
                                     family = gaussian(),
                                     boot_type = "BRR",
                                     num_boots = 500,
                                     parallel = TRUE,
                                     nknots_min = 20,
                                     nknots_min_fpca = 35,
                                     n_cores = parallelly::availableCores() - 1,
                                     seed = 2213)

  write_rds(model_fit_mims_h, here::here("results", "models", "fosr_mims_height.rds"))
} else model_fit_mims_h = read_rds(here::here("results", "models", "fosr_mims_height.rds"))


if (!file.exists(here::here("results", "models", "fosr_steps_height.rds")) || force ) {
  steps_sl = read_rds(here::here("data", "steps_1440_valid_persub.rds")) |>
    left_join(height_key, by = "SEQN") |>
    select(starts_with("min"), gender, cat_age_coarse, cat_race, cat_bmi_coarse, height_cent,
           psu, strata, wt_4yr) |>
    filter(!is.na(cat_bmi_coarse), !is.na(height_cent))

  steps_mat = steps_sl |>
    dplyr::select(starts_with("min")) |>
    as.matrix()

  steps_sl = steps_sl |>
    dplyr::select(-starts_with("min")) |>
    mutate(y_mat = steps_mat) |>
    rename(weight = wt_4yr)

  model_fit_steps_h = svyfosr::svyfui(y_mat ~ gender + cat_age_coarse + cat_race + cat_bmi_coarse + height_cent,
                                      data = steps_sl,
                                      weights = weight,
                                      family = gaussian(),
                                      boot_type = "BRR",
                                      num_boots = 500,
                                      parallel = TRUE,
                                      nknots_min = 20,
                                      nknots_min_fpca = 35,
                                      n_cores = parallelly::availableCores() - 1,
                                      seed = 2213)

  write_rds(model_fit_steps_h, here::here("results", "models", "fosr_steps_height.rds"))
} else model_fit_steps_h = read_rds(here::here("results", "models", "fosr_steps_height.rds"))

mims_coef_h = model_fit_mims_h$tidy_df
steps_coef_h = model_fit_steps_h$tidy_df

## main (no height) male curves for comparison, dashed line
## these are from m06, skipped if not there
mims_coef_main = steps_coef_main = NULL
if (file.exists(here::here("results", "models", "fosr_mims.rds"))) {
  mims_coef_main = read_rds(here::here("results", "models", "fosr_mims.rds"))$tidy_df |>
    filter(var_name == "genderMale")
}
if (file.exists(here::here("results", "models", "fosr_steps.rds"))) {
  steps_coef_main = read_rds(here::here("results", "models", "fosr_steps.rds"))$tidy_df |>
    filter(var_name == "genderMale")
}

p_mims_h =
  mims_coef_h |>
  filter(var_name == "genderMale") |>
  ggplot(aes(x = l, y = beta_hat)) +
  geom_ribbon(aes(ymin = lower_joint, ymax = upper_joint, fill = "Joint"), alpha = .25) +
  geom_ribbon(aes(ymin = lower_pw, ymax = upper_pw, fill = "Pointwise"), alpha = .5) +
  geom_line(linewidth = 1.1) +
  geom_line(data = mims_coef_main, linewidth = 1, linetype = "dotted", color = "#A50021") +
  scale_x_continuous(breaks = seq(120, 1440, 240), labels = c("02:00", "06:00", "10:00", "14:00", "18:00", "22:00")) +
  labs(x = "Time of Day", y = "MIMS per Minute: Male minus Female", title = "Difference in MIMS",
       subtitle = "Controlling for age, BMI, race/ethnicity, and height") +
  geom_hline(aes(yintercept = 0), color = "#666666", linetype = "dashed", linewidth = 1.1) +
  scale_fill_manual(values = c("Joint" = "#72D9FFFF", "Pointwise" = "#3FA0FFFF"),
                    name = "Confidence Band Type")  +
  theme(legend.position = "bottom")

p_steps_h =
  steps_coef_h |>
  filter(var_name == "genderMale") |>
  ggplot(aes(x = l, y = beta_hat)) +
  geom_ribbon(aes(ymin = lower_joint, ymax = upper_joint, fill = "Joint"), alpha = .25) +
  geom_ribbon(aes(ymin = lower_pw, ymax = upper_pw, fill = "Pointwise"), alpha = .5) +
  geom_line(linewidth = 1.1) +
  geom_line(data = steps_coef_main, linewidth = 1, linetype = "dotted", color = "#A50021") +
  scale_x_continuous(breaks = seq(120, 1440, 240), labels = c("02:00", "06:00", "10:00", "14:00", "18:00", "22:00")) +
  labs(x = "Time of Day", y = "Steps per Minute: Male minus Female", title = "Difference in Steps",
       subtitle = "Controlling for age, BMI, race/ethnicity, and height") +
  geom_hline(aes(yintercept = 0), color = "#666666", linetype = "dashed", linewidth = 1.1) +
  scale_fill_manual(values = c("Joint" = "#72D9FFFF", "Pointwise" = "#3FA0FFFF"),
                    name = "Confidence Band Type")  +
  theme(legend.position = "bottom")

p_mims_h + p_steps_h + plot_layout(guides = "collect") + plot_annotation(tag_levels = "A") &
  theme(legend.position = "bottom")

png(here::here("figures", "fosr_res_height.png"), width = 12, height = 6, units = "in", res = 350)
p_mims_h + p_steps_h + plot_layout(guides = "collect", axes = "collect") + plot_annotation(tag_levels = "A") &
  theme(legend.position = "bottom")
dev.off()
