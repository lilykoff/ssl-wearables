## sensitivity analysis: relax inclusion to >= 1 valid day (main = >= 3 valid days)
## adults only, same valid day definition (valid_day_key.rds), modified actinet only
## reruns: 1. linear regressions (m04), 2. twofold decompositions (m07), 3. state regressions (m08)
library(tidyverse)
library(survey)
theme_set(theme_light(base_size = 14))
force = FALSE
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

## valid days only 
valid_sens =
  summaries |>
  inner_join(valid_key, by = join_by(SEQN, PAXDAYM)) |>
  select(SEQN, PAXDAYM, contains("v3"), contains("nhanes"), steps) |>
  rename_with(.cols = contains("v3"), ~sub("v3.*", "", .x))

valid_summarized =
  valid_sens |>
  group_by(SEQN) |>
  summarize(across(-PAXDAYM, ~mean(.x, na.rm = TRUE)),
            n_valid_days = n(),
            .groups = "drop") |>
  mutate(across(.cols = everything(), ~if_else(is.nan(.x), NA, .x)))

subj_1d =
  valid_summarized |>
  left_join(covars, by = "SEQN") |>
  filter(n_valid_days >= 1, age_in_years_at_screening >= 18) |>
  mutate(cat_race =
           case_when(race_hispanic_origin == "Non-Hispanic White" ~ "NH White",
                     race_hispanic_origin == "Non-Hispanic Black" ~ "NH Black",
                     race_hispanic_origin %in% c("Other Hispanic", "Mexican American") ~ "Hispanic",
                     .default = "Other"),
         cat_race = factor(cat_race, levels = c("NH White", "NH Black", "Hispanic", "Other")),
         wt_4yr = full_sample_2_year_mec_exam_weight / 2,
         wt_4yr_norm = wt_4yr / mean(wt_4yr),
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

write_rds(subj_1d, here::here("results", "subj_df_include_sens_1day.rds"))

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


svy_df_v2 = svydesign(data=subj_1d, id=~masked_variance_pseudo_psu, strata=~masked_variance_pseudo_stratum,
                      weights=~wt_4yr_norm, nest=TRUE)    

svy_df_v2 |> 
  tbl_svysummary(include = c(n_valid_days, gender, data_release_cycle, 
                             actinet_sleep, actinet_sed,  
                             actinet_light, actinet_mv, 
                             steps, nhanes_mims, cat_age,
                             race_hispanic_origin, cat_bmi),
                 by = gender, 
                 statistic = list(all_continuous() ~ "{mean} ({sd})")) |> 
  kableExtra::kable(format = "latex", booktabs = TRUE) |> 
  kableExtra::kable_styling(latex_options = c("hold_position")) 

###########
# 1. linear regressions
###########

svy_1d = svydesign(data=subj_1d, id=~masked_variance_pseudo_psu, strata=~masked_variance_pseudo_stratum,
                   weights=~wt_4yr_norm, nest=TRUE)

model_steps_1d = svyglm(steps ~ gender + cat_age_coarse + cat_race + cat_bmi_coarse,
                        design = svy_1d)
model_mims_1d = svyglm(nhanes_mims ~ gender + cat_age_coarse + cat_race + cat_bmi_coarse,
                       design = svy_1d)

broom::tidy(model_steps_1d, conf.int = TRUE)
broom::tidy(model_mims_1d, conf.int = TRUE)

# write_rds(list(steps = model_steps_1d, mims = model_mims_1d),
#           here::here("results", "models", "linear_regs_1day.rds"))

stargazer::stargazer(model_mims_1d, model_steps_1d, single.row = TRUE, digits = 1, ci = TRUE,
                     font.size = "small",
                     covariate.labels = c("Male",
                                          "Age 30-39", "Age 40-49",
                                          "Age 50-59", "Age 60-69", "Age 70+",
                                          "Non-Hispanic Black", "Hispanic", "Other race",
                                          "BMI Overweight/Obese"))

###########
# 2. decompositions (twofold only)
###########

# comparison is male minus female
df_decomp =
  subj_1d |>
  mutate(male = gender == "Male",
         light_cent = actinet_light - weighted.mean(actinet_light, na.rm = TRUE, w = wt_4yr_norm),
         sed_cent = actinet_sed - weighted.mean(actinet_sed, na.rm = TRUE, w = wt_4yr_norm),
         mv_cent = actinet_mv - weighted.mean(actinet_mv, na.rm = TRUE, w = wt_4yr_norm)) |>
  dplyr::select(steps, male, nhanes_mims, cat_race, contains("cent"),
                cat_age_coarse, cat_bmi_coarse, actinet_light, actinet_sed, actinet_mv,
                weight = wt_4yr,
                psu = masked_variance_pseudo_psu,
                strata = masked_variance_pseudo_stratum)

if (!file.exists(here::here("results", "models", "twofold_steps_1day.rds")) || force) {
  set.seed(2213)
  twofold_steps_1d = OaxacaBlinder::OaxacaBlinderDecomp(
    steps ~ cat_age_coarse + cat_bmi_coarse + cat_race + sed_cent + light_cent + mv_cent | male,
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
  write_rds(twofold_steps_1d, here::here("results", "models", "twofold_steps_1day.rds"))
} else twofold_steps_1d = read_rds(here::here("results", "models", "twofold_steps_1day.rds"))

if (!file.exists(here::here("results", "models", "twofold_mims_1day.rds")) || force) {
  set.seed(2213)
  twofold_mims_1d = OaxacaBlinder::OaxacaBlinderDecomp(
    nhanes_mims ~ cat_age_coarse + cat_bmi_coarse + cat_race + sed_cent + light_cent + mv_cent | male,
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
  write_rds(twofold_mims_1d, here::here("results", "models", "twofold_mims_1day.rds"))
} else twofold_mims_1d = read_rds(here::here("results", "models", "twofold_mims_1day.rds"))

summary(twofold_steps_1d)
summary(twofold_mims_1d)

t1 = overall_table(twofold_steps_1d) |>
  select(term, estimate, pct_of_gap, lb = `2.5%`, ub = `97.5%`) |>
  filter(!term %in% c("unexplained_a", "unexplained_b")) |>
  mutate(across(c(estimate, lb, ub), ~round(.x, 0)),
         across(c(pct_of_gap), ~round(.x, 1))) |>
  mutate(type = "Steps")
rownames(t1) <- NULL

t2 = overall_table(twofold_mims_1d) |>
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
  subj_1d |>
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
m3 = svyglm(mv_rate_steps ~ gender + cat_age_coarse + cat_bmi_coarse + cat_race + steps,
            design = svy_df, family = gaussian())

m4 = svyglm(sed_rate_mims ~ gender + cat_age_coarse + cat_bmi_coarse + cat_race + nhanes_mims,
            design = svy_df, family = gaussian())
m5 = svyglm(light_rate_mims ~ gender + cat_age_coarse + cat_bmi_coarse + cat_race + nhanes_mims,
            design = svy_df, family = gaussian())
m6 = svyglm(mv_rate_mims ~ gender + cat_age_coarse + cat_bmi_coarse + cat_race + nhanes_mims,
            design = svy_df, family = gaussian())

# write_rds(list(sed_steps = m1, light_steps = m2, mv_steps = m3,
#                sed_mims = m4, light_mims = m5, mv_mims = m6),
#           here::here("results", "models", "state_regs_1day.rds"))

bonf_adj = function(x) (x * 6)

stargazer::stargazer(m4, m5, m6, m1, m2, m3, single.row = TRUE, digits = 1, report= "vc*",
                     apply.p = bonf_adj,
                     font.size = "small",
                     covariate.labels = c("Male",
                                          "Age 30-39", "Age 40-49",
                                          "Age 50-59", "Age 60-69", "Age 70+", "BMI Overweight/Obese",
                                          "Non-Hispanic Black", "Hispanic", "Other race", "MIMS (per 1000)",
                                          "Steps (per 1000)"))
