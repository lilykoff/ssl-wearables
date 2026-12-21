remotes::install_github("lilykoff/OaxacaBlinder@f2d8b8b19826e087330b2464c0e219e5ebbde674")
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
  
  # add the gap itself on top
  gap_row <- data.frame(term = "gap", estimate = x$gaps$gap, pct_of_gap = 100)
  if (!is.null(x$bootstraps)) {
    g <- x$bootstraps$gaps["gap", ]
    gap_row <- cbind(gap_row, g)
  }
  rbind(gap_row, out)
}

library(tidyverse)


subj = read_rds(here::here("results", "subj_df_include.rds"))
## get rid of the centering?! 
# potentially center light, sed, mv 
# normalize wets 
df_temp =
  subj |> 
  mutate(cat_bmi = case_when(
    cat_bmi %in% c("Underweight", "Normal") ~ "Underweight/Normal",
    cat_bmi %in% c("Overweight", "Obese") ~ "Overweight/Obese",
    .default = cat_bmi
  ),
  cat_age = 
    case_when(
      cat_age %in% c("[70,80)", "80+") ~ "70+",
      .default = cat_age
    ),
  cat_bmi = factor(cat_bmi, levels = c("Underweight/Normal", "Overweight/Obese"))) |> 
  mutate(male = gender == "Male",
         light_cent = actinet_light - weighted.mean(actinet_light, na.rm = TRUE, weights = wt_4yr_norm),
         sed_cent = actinet_sed - weighted.mean(actinet_sed, na.rm = TRUE, weights = wt_4yr_norm),
         mv_cent = actinet_mv - weighted.mean(actinet_mv, na.rm = TRUE, weights = wt_4yr_norm)) |> 
  dplyr::select(steps, male, nhanes_mims, cat_race, contains("cent"),
                cat_age, cat_bmi, actinet_light, actinet_sed, actinet_mv,
                weight = wt_4yr,
                psu = masked_variance_pseudo_psu,
                strata = masked_variance_pseudo_stratum) 



# comparison is male minus female 
# group A: male, group B: female
# positive diff means males advantage 
threefold_steps = OaxacaBlinder::OaxacaBlinderDecomp(
  steps ~ cat_age + cat_bmi + cat_race + sed_cent + light_cent + mv_cent | male, 
  data = df_temp,
  weights = "weight",
  bootstrap_method = "brr_random",
  strata = "strata",
  viewpoint_group = FALSE, # meaning viewpoint group is female
  psu = "psu",
  type = "threefold",
  baseline_invariant = TRUE,
  n_bootstraps = 500
)


twofold_steps = OaxacaBlinder::OaxacaBlinderDecomp(
  # steps ~ cat_age + cat_bmi + cat_race + actinet_sed + actinet_light + actinet_mv | male, 
  steps ~ cat_age + cat_bmi + cat_race + sed_cent + light_cent + mv_cent | male, 
  data = df_temp,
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

threefold_mims = OaxacaBlinder::OaxacaBlinderDecomp(
  nhanes_mims ~ cat_age + cat_bmi + cat_race + sed_cent + light_cent + mv_cent | male, 
  data = df_temp,
  weights = "weight",
  bootstrap_method = "brr_random",
  strata = "strata",
  viewpoint_group = FALSE, # meaning viewpoint group is female
  psu = "psu",
  type = "threefold",
  baseline_invariant = TRUE,
  n_bootstraps = 500
)


twofold_mims = OaxacaBlinder::OaxacaBlinderDecomp(
  nhanes_mims ~ cat_age + cat_bmi + cat_race + sed_cent + light_cent + mv_cent | male, 
  data = df_temp,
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

summary(twofold_mims)
summary(twofold_steps)

coef(twofold_steps)
coef(threefold_steps, ci = TRUE)

summary(twofold_mims)
summary(twofold_steps) 



t1 = overall_table(twofold_steps) |> 
  select(term, estimate, pct_of_gap, lb = `2.5%`, ub = `97.5%`) |> 
  filter(!term %in% c("unexplained_a", "unexplained_b")) |> 
  mutate(across(c(estimate, lb, ub), ~round(.x, 0)),
         across(c(pct_of_gap), ~round(.x, 1))) |> 
  mutate(type = "Steps")
rownames(t1) <- NULL

t2 = overall_table(twofold_mims) |> 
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

p = coef(twofold_steps, ci = TRUE) |> 
  as_tibble() |> 
  janitor::clean_names() |> 
  mutate(type = "Steps") |> 
  bind_rows(coef(twofold_mims, ci = TRUE) |> 
              as_tibble() |> 
              janitor::clean_names() |> 
              mutate(type = "MIMS")) |> 
  filter(coef_type %in% c("unexplained", "explained")) |>
  mutate(term = factor(term, levels = c("(Intercept)", "cat_age[18,30)", "cat_age[30,40)", "cat_age[40,50)",
                                        "cat_age[50,60)", "cat_age[60,70)", "cat_age70+", "cat_bmiOverweight/Obese",
                                      "cat_bmiUnderweight/Normal", "cat_raceHispanic", "cat_raceNH Black", "cat_raceNH White", "cat_raceOther", "sed_cent", "light_cent", "mv_cent"),
                       labels = c("Intercept", "Age 18-29", "Age 30-39", "Age 40-49", 
                       "Age 50-59", "Age 60-69", "Age 70+", "BMI Overweight/Obese", "BMI Underweight/Normal", "Hispanic", 
                       "Non-Hispanic Black", "Non-Hispanic white", "Other race", "Sedentary time", "Light time", "MVPA time"))) |>
  ggplot(aes(y = term, color = coef_type)) +
  geom_errorbar(aes(x = coefficient, xmin = x2_5_percent, xmax = x97_5_percent), width = .1, position = position_dodge(width = .25)) +
  geom_point(aes(x = coefficient), position = position_dodge(width = .25)) +
  facet_wrap(.~type, scales = "free_x") +
  geom_vline(aes(xintercept = 0), linetype = "dashed") +
  labs(x = "Coefficient", y = "") +
  scale_color_manual(values = c("#A50021", "#290AD8"), name = "Component", labels = c("Explained", "Unexplained")) +
  theme_light() +
  theme(legend.position = "bottom") 

png(here::here("figures", "twofold_decomp.png"), width = 12, height = 8, units = "in", res = 350)
p
dev.off()

summary(threefold_steps)
summary(threefold_mims)
df_plt =
  coef(threefold_steps, ci = TRUE) |> 
  as_tibble() |> 
  janitor::clean_names() |> 
  mutate(var = "Steps") |> 
  bind_rows(coef(threefold_mims, ci = TRUE) |> 
              as_tibble() |> 
              janitor::clean_names() |> 
              mutate(var = "MIMS"))

# endowments: (X_m - X_f) * beta_f
# coefficients: X_f * (beta_m - beta_f)
# intxn: (X_m - X_f) * (beta_m - beta_f) 

p2 = 
  df_plt |> 
  filter(term != "(Intercept)") |>
  filter(coef_type != "interaction") |>
  mutate(coef_type = factor(coef_type, levels = c("endowments", "coefficients"), labels = c("Endowments", "Coefficients")),
         term = factor(term, levels = c("(Intercept)", "cat_age[18,30)", "cat_age[30,40)", "cat_age[40,50)",
                                               "cat_age[50,60)", "cat_age[60,70)", "cat_age70+", "cat_bmiOverweight/Obese",
                                               "cat_bmiUnderweight/Normal", "cat_raceHispanic", "cat_raceNH Black", "cat_raceNH White", "cat_raceOther", "sed_cent", "light_cent", "mv_cent"),
                              labels = c("Intercept", "Age 18-29", "Age 30-39", "Age 40-49", 
                                         "Age 50-59", "Age 60-69", "Age 70+", "BMI Overweight/Obese", "BMI Underweight/Normal", "Hispanic", 
                                         "Non-Hispanic Black", "Non-Hispanic white", "Other race", "Sedentary time", "Light time", "MVPA time"))) |> 
  ggplot(aes(y = term, color = coef_type)) +
  geom_errorbar(aes(x = coefficient, xmin = x2_5_percent, xmax = x97_5_percent), width = .1, position = position_dodge(width = .25)) +
  geom_point(aes(x = coefficient), position = position_dodge(width = .25)) +
  facet_wrap(.~var, scales = "free_x") +
  geom_vline(aes(xintercept = 0), linetype = "dashed") +
  labs(x = "Coefficient", y = "") +
  scale_color_manual(values = c("#A50021", "#290AD8"), name = "Component", labels = c("Endowments", "Coefficients")) +
  theme_light() +
  theme(legend.position = "bottom") 


png(here::here("figures", "threefold_decomp.png"), width = 12, height = 8, units = "in", res = 350)
p2
dev.off()


t1 = overall_table(threefold_steps) |> 
  select(term, estimate, pct_of_gap, lb = `2.5%`, ub = `97.5%`) |> 
  mutate(across(c(estimate, lb, ub), ~round(.x, 0)),
         across(c(pct_of_gap), ~round(.x, 1))) |> 
  mutate(type = "Steps")

rownames(t1) <- NULL

t2 = overall_table(threefold_mims) |> 
  select(term, estimate, pct_of_gap, lb = `2.5%`, ub = `97.5%`) |> 
  mutate(across(c(estimate, lb, ub), ~round(.x, 0)),
         across(c(pct_of_gap), ~round(.x, 1))) |> 
  mutate(type = "MIMS")

rownames(t2) <- NULL

bind_rows(t1, t2) |> 
  mutate(ci = glue::glue("({lb}, {ub})")) |> 
  select(type, term, estimate, ci, pct_of_gap) |> 
  kableExtra::kable(format = "latex", booktabs = TRUE)

####### sensitivity analysis 

subj = read_rds(here::here("results", "subj_df_include_sens.rds"))

df_temp =
  subj |> 
  mutate(cat_bmi = case_when(
    cat_bmi %in% c("Underweight", "Normal") ~ "Underweight/Normal",
    cat_bmi %in% c("Overweight", "Obese") ~ "Overweight/Obese",
    .default = cat_bmi
  ),
  cat_age = 
    case_when(
      cat_age %in% c("[70,80)", "80+") ~ "70+",
      .default = cat_age
    ),
  cat_bmi = factor(cat_bmi, levels = c("Underweight/Normal", "Overweight/Obese"))) |> 
  mutate(male = gender == "Male",
         light_cent = actinet_light - weighted.mean(actinet_light, na.rm = TRUE, weights = wt_4yr_norm),
         sed_cent = actinet_sed - weighted.mean(actinet_sed, na.rm = TRUE, weights = wt_4yr_norm),
         mv_cent = actinet_mv - weighted.mean(actinet_mv, na.rm = TRUE, weights = wt_4yr_norm)) |> 
  dplyr::select(steps, male, nhanes_mims, cat_race, contains("cent"),
                cat_age, cat_bmi, actinet_light, actinet_sed, actinet_mv,
                weight = wt_4yr,
                psu = masked_variance_pseudo_psu,
                strata = masked_variance_pseudo_stratum) 



# comparison is male minus female 
# group A: male, group B: female
# positive diff means males advantage 
threefold_steps = OaxacaBlinder::OaxacaBlinderDecomp(
  steps ~ cat_age + cat_bmi + cat_race + sed_cent + light_cent + mv_cent | male, 
  data = df_temp,
  weights = "weight",
  bootstrap_method = "brr_random",
  strata = "strata",
  viewpoint_group = FALSE, # meaning viewpoint group is female
  psu = "psu",
  type = "threefold",
  baseline_invariant = TRUE,
  n_bootstraps = 500
)


twofold_steps = OaxacaBlinder::OaxacaBlinderDecomp(
  # steps ~ cat_age + cat_bmi + cat_race + actinet_sed + actinet_light + actinet_mv | male, 
  steps ~ cat_age + cat_bmi + cat_race + sed_cent + light_cent + mv_cent | male, 
  data = df_temp,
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

threefold_mims = OaxacaBlinder::OaxacaBlinderDecomp(
  nhanes_mims ~ cat_age + cat_bmi + cat_race + sed_cent + light_cent + mv_cent | male, 
  data = df_temp,
  weights = "weight",
  bootstrap_method = "brr_random",
  strata = "strata",
  viewpoint_group = FALSE, # meaning viewpoint group is female
  psu = "psu",
  type = "threefold",
  baseline_invariant = TRUE,
  n_bootstraps = 500
)


twofold_mims = OaxacaBlinder::OaxacaBlinderDecomp(
  nhanes_mims ~ cat_age + cat_bmi + cat_race + sed_cent + light_cent + mv_cent | male, 
  data = df_temp,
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

summary(twofold_mims)
summary(twofold_steps)

coef(twofold_steps)
coef(threefold_steps, ci = TRUE)

summary(twofold_mims)
summary(twofold_steps) 



t1 = overall_table(twofold_steps) |> 
  select(term, estimate, pct_of_gap, lb = `2.5%`, ub = `97.5%`) |> 
  filter(!term %in% c("unexplained_a", "unexplained_b")) |> 
  mutate(across(c(estimate, lb, ub), ~round(.x, 0)),
         across(c(pct_of_gap), ~round(.x, 1))) |> 
  mutate(type = "Steps")
rownames(t1) <- NULL

t2 = overall_table(twofold_mims) |> 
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

p = coef(twofold_steps, ci = TRUE) |> 
  as_tibble() |> 
  janitor::clean_names() |> 
  mutate(type = "Steps") |> 
  bind_rows(coef(twofold_mims, ci = TRUE) |> 
              as_tibble() |> 
              janitor::clean_names() |> 
              mutate(type = "MIMS")) |> 
  filter(coef_type %in% c("unexplained", "explained")) |>
  mutate(term = factor(term, levels = c("(Intercept)", "cat_age[18,30)", "cat_age[30,40)", "cat_age[40,50)",
                                        "cat_age[50,60)", "cat_age[60,70)", "cat_age70+", "cat_bmiOverweight/Obese",
                                        "cat_bmiUnderweight/Normal", "cat_raceHispanic", "cat_raceNH Black", "cat_raceNH White", "cat_raceOther", "sed_cent", "light_cent", "mv_cent"),
                       labels = c("Intercept", "Age 18-29", "Age 30-39", "Age 40-49", 
                                  "Age 50-59", "Age 60-69", "Age 70+", "BMI Overweight/Obese", "BMI Underweight/Normal", "Hispanic", 
                                  "Non-Hispanic Black", "Non-Hispanic white", "Other race", "Sedentary time", "Light time", "MVPA time"))) |>
  ggplot(aes(y = term, color = coef_type)) +
  geom_errorbar(aes(x = coefficient, xmin = x2_5_percent, xmax = x97_5_percent), width = .1, position = position_dodge(width = .25)) +
  geom_point(aes(x = coefficient), position = position_dodge(width = .25)) +
  facet_wrap(.~type, scales = "free_x") +
  geom_vline(aes(xintercept = 0), linetype = "dashed") +
  labs(x = "Coefficient", y = "") +
  scale_color_manual(values = c("#A50021", "#290AD8"), name = "Component", labels = c("Explained", "Unexplained")) +
  theme_light() +
  theme(legend.position = "bottom") 

png(here::here("figures", "twofold_decomp.png"), width = 12, height = 8, units = "in", res = 350)
p
dev.off()

summary(threefold_steps)
summary(threefold_mims)
df_plt =
  coef(threefold_steps, ci = TRUE) |> 
  as_tibble() |> 
  janitor::clean_names() |> 
  mutate(var = "Steps") |> 
  bind_rows(coef(threefold_mims, ci = TRUE) |> 
              as_tibble() |> 
              janitor::clean_names() |> 
              mutate(var = "MIMS"))

# endowments: (X_m - X_f) * beta_f
# coefficients: X_f * (beta_m - beta_f)
# intxn: (X_m - X_f) * (beta_m - beta_f) 

p2 = 
  df_plt |> 
  filter(term != "(Intercept)") |>
  filter(coef_type != "interaction") |>
  mutate(coef_type = factor(coef_type, levels = c("endowments", "coefficients"), labels = c("Endowments", "Coefficients")),
         term = factor(term, levels = c("(Intercept)", "cat_age[18,30)", "cat_age[30,40)", "cat_age[40,50)",
                                        "cat_age[50,60)", "cat_age[60,70)", "cat_age70+", "cat_bmiOverweight/Obese",
                                        "cat_bmiUnderweight/Normal", "cat_raceHispanic", "cat_raceNH Black", "cat_raceNH White", "cat_raceOther", "sed_cent", "light_cent", "mv_cent"),
                       labels = c("Intercept", "Age 18-29", "Age 30-39", "Age 40-49", 
                                  "Age 50-59", "Age 60-69", "Age 70+", "BMI Overweight/Obese", "BMI Underweight/Normal", "Hispanic", 
                                  "Non-Hispanic Black", "Non-Hispanic white", "Other race", "Sedentary time", "Light time", "MVPA time"))) |> 
  ggplot(aes(y = term, color = coef_type)) +
  geom_errorbar(aes(x = coefficient, xmin = x2_5_percent, xmax = x97_5_percent), width = .1, position = position_dodge(width = .25)) +
  geom_point(aes(x = coefficient), position = position_dodge(width = .25)) +
  facet_wrap(.~var, scales = "free_x") +
  geom_vline(aes(xintercept = 0), linetype = "dashed") +
  labs(x = "Coefficient", y = "") +
  scale_color_manual(values = c("#A50021", "#290AD8"), name = "Component", labels = c("Endowments", "Coefficients")) +
  theme_light() +
  theme(legend.position = "bottom") 


png(here::here("figures", "threefold_decomp.png"), width = 12, height = 8, units = "in", res = 350)
p2
dev.off()


t1 = overall_table(threefold_steps) |> 
  select(term, estimate, pct_of_gap, lb = `2.5%`, ub = `97.5%`) |> 
  mutate(across(c(estimate, lb, ub), ~round(.x, 0)),
         across(c(pct_of_gap), ~round(.x, 1))) |> 
  mutate(type = "Steps")

rownames(t1) <- NULL

t2 = overall_table(threefold_mims) |> 
  select(term, estimate, pct_of_gap, lb = `2.5%`, ub = `97.5%`) |> 
  mutate(across(c(estimate, lb, ub), ~round(.x, 0)),
         across(c(pct_of_gap), ~round(.x, 1))) |> 
  mutate(type = "MIMS")

rownames(t2) <- NULL

bind_rows(t1, t2) |> 
  mutate(ci = glue::glue("({lb}, {ub})")) |> 
  select(type, term, estimate, ci, pct_of_gap) |> 
  kableExtra::kable(format = "latex", booktabs = TRUE)
