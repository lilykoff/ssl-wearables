# remotes::install_github("lilykoff/OaxacaBlinder@f2d8b8b19826e087330b2464c0e219e5ebbde674")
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
if(!dir.exists(here::here("results", "models"))) dir.create(here::here("results", "models"))
force = FALSE
library(tidyverse)
theme_set(theme_light(base_size = 14))

#### read in data 

subj = read_rds(here::here("results", "subj_df_include.rds"))

df_temp =
  subj |> 
  mutate(male = gender == "Male",
         light_cent = actinet_light - weighted.mean(actinet_light, na.rm = TRUE, w =  wt_4yr_norm),
         sed_cent = actinet_sed - weighted.mean(actinet_sed, na.rm = TRUE, w =  wt_4yr_norm),
         mv_cent = actinet_mv - weighted.mean(actinet_mv, na.rm = TRUE, w =  wt_4yr_norm)) |> 
  dplyr::select(steps, male, nhanes_mims, cat_race, contains("cent"),
                cat_age_coarse, cat_bmi_coarse, actinet_light, actinet_sed, actinet_mv,
                weight = wt_4yr,
                psu = masked_variance_pseudo_psu,
                strata = masked_variance_pseudo_stratum) 

subj_sens = read_rds(here::here("results", "subj_df_include_sens.rds"))

df_temp_sens = 
  subj_sens |> 
  mutate(male = gender == "Male",
         light_cent = actinet_light - weighted.mean(actinet_light, na.rm = TRUE, w = wt_4yr_norm),
         sed_cent = actinet_sed - weighted.mean(actinet_sed, na.rm = TRUE, w = wt_4yr_norm),
         mv_cent = actinet_mv - weighted.mean(actinet_mv, na.rm = TRUE, w = wt_4yr_norm)) |> 
  dplyr::select(steps, male, nhanes_mims, cat_race, contains("cent"),
                cat_age_coarse, cat_bmi_coarse, actinet_light, actinet_sed, actinet_mv,
                weight = wt_4yr,
                psu = masked_variance_pseudo_psu,
                strata = masked_variance_pseudo_stratum) 


###########
# run models 
###########

# group A: male, group B: female
# positive diff means males advantage 

if (!file.exists(here::here("results", "models", "threefold_steps.rds")) || force) {
  set.seed(2213)
  threefold_steps = OaxacaBlinder::OaxacaBlinderDecomp(
    steps ~ cat_age_coarse + cat_bmi_coarse + cat_race + sed_cent + light_cent + mv_cent | male, 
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
  
  write_rds(threefold_steps, here::here("results", "models", "threefold_steps.rds"))
} else threefold_steps =  read_rds(here::here("results", "models", "threefold_steps.rds"))


if (!file.exists(here::here("results", "models", "twofold_steps.rds")) || force) {
  set.seed(2213)
  twofold_steps = OaxacaBlinder::OaxacaBlinderDecomp(
    steps ~ cat_age_coarse + cat_bmi_coarse + cat_race + sed_cent + light_cent + mv_cent | male, 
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
  
  write_rds(twofold_steps, here::here("results", "models", "twofold_steps.rds"))
} else twofold_steps =  read_rds(here::here("results", "models", "twofold_steps.rds"))


if (!file.exists(here::here("results", "models", "threefold_mims.rds")) || force) {
  set.seed(2213)
  threefold_mims = OaxacaBlinder::OaxacaBlinderDecomp(
    nhanes_mims ~ cat_age_coarse + cat_bmi_coarse + cat_race + sed_cent + light_cent + mv_cent | male, 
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
  
  write_rds(threefold_mims, here::here("results", "models", "threefold_mims.rds"))
} else threefold_mims =  read_rds(here::here("results", "models", "threefold_mims.rds"))


if (!file.exists(here::here("results", "models", "twofold_mims.rds")) || force) {
  set.seed(2213)
  twofold_mims = OaxacaBlinder::OaxacaBlinderDecomp(
    nhanes_mims ~ cat_age_coarse + cat_bmi_coarse + cat_race + sed_cent + light_cent + mv_cent | male, 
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
  
  write_rds(twofold_mims, here::here("results", "models", "twofold_mims.rds"))
} else twofold_mims =  read_rds(here::here("results", "models", "twofold_mims.rds"))

###### 
# run models sensitivity 
######
if (!file.exists(here::here("results", "models", "threefold_steps_sens.rds")) || force) {
  set.seed(2213)
  threefold_steps_sens = OaxacaBlinder::OaxacaBlinderDecomp(
    steps ~ cat_age_coarse + cat_bmi_coarse + cat_race + sed_cent + light_cent + mv_cent | male, 
    data = df_temp_sens,
    weights = "weight",
    bootstrap_method = "brr_random",
    strata = "strata",
    viewpoint_group = FALSE, # meaning viewpoint group is female
    psu = "psu",
    type = "threefold",
    baseline_invariant = TRUE,
    n_bootstraps = 500
  )
  
  write_rds(threefold_steps_sens, here::here("results", "models", "threefold_steps_sens.rds"))
} else threefold_steps_sens =  read_rds(here::here("results", "models", "threefold_steps_sens.rds"))


if (!file.exists(here::here("results", "models", "twofold_steps_sens.rds")) || force) {
  set.seed(2213)
  twofold_steps_sens = OaxacaBlinder::OaxacaBlinderDecomp(
    steps ~ cat_age_coarse + cat_bmi_coarse + cat_race + sed_cent + light_cent + mv_cent | male, 
    data = df_temp_sens,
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
  
  write_rds(twofold_steps_sens, here::here("results", "models", "twofold_steps_sens.rds"))
} else twofold_steps_sens =  read_rds(here::here("results", "models", "twofold_steps_sens.rds"))


if (!file.exists(here::here("results", "models", "threefold_mims_sens.rds")) || force) {
  set.seed(2213)
  threefold_mims_sens = OaxacaBlinder::OaxacaBlinderDecomp(
    nhanes_mims ~ cat_age_coarse + cat_bmi_coarse + cat_race + sed_cent + light_cent + mv_cent | male, 
    data = df_temp_sens,
    weights = "weight",
    bootstrap_method = "brr_random",
    strata = "strata",
    viewpoint_group = FALSE, # meaning viewpoint group is female
    psu = "psu",
    type = "threefold",
    baseline_invariant = TRUE,
    n_bootstraps = 500
  )
  
  write_rds(threefold_mims_sens, here::here("results", "models", "threefold_mims_sens.rds"))
} else threefold_mims_sens =  read_rds(here::here("results", "models", "threefold_mims_sens.rds"))


if (!file.exists(here::here("results", "models", "twofold_mims_sens.rds")) || force) {
  set.seed(2213)
  twofold_mims_sens = OaxacaBlinder::OaxacaBlinderDecomp(
    nhanes_mims ~ cat_age_coarse + cat_bmi_coarse + cat_race + sed_cent + light_cent + mv_cent | male, 
    data = df_temp_sens,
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
  
  write_rds(twofold_mims_sens, here::here("results", "models", "twofold_mims_sens.rds"))
} else twofold_mims_sens =  read_rds(here::here("results", "models", "twofold_mims_sens.rds"))



######
# summarize results 
#####

# primary: twofold models 
summary(twofold_mims)
summary(twofold_mims_sens)

summary(twofold_steps)
summary(twofold_steps_sens)



## primary result - use modified actinet
t1 = overall_table(twofold_steps_sens) |> 
  select(term, estimate, pct_of_gap, lb = `2.5%`, ub = `97.5%`) |> 
  filter(!term %in% c("unexplained_a", "unexplained_b")) |> 
  mutate(across(c(estimate, lb, ub), ~round(.x, 0)),
         across(c(pct_of_gap), ~round(.x, 1))) |> 
  mutate(type = "Steps")
rownames(t1) <- NULL

t2 = overall_table(twofold_mims_sens) |> 
  select(term, estimate, pct_of_gap, lb = `2.5%`, ub = `97.5%`) |> 
  filter(!term %in% c("unexplained_a", "unexplained_b")) |> 
  mutate(across(c(estimate, lb, ub), ~round(.x, 0)),
         across(c(pct_of_gap), ~round(.x, 1))) |> 
  mutate(type = "MIMS")
rownames(t2) <- NULL

### table: twofold, summary 
bind_rows(t1, t2) |> 
  mutate(ci = glue::glue("({lb}, {ub})")) |> 
  select(type, term, estimate, ci, pct_of_gap) |> 
  mutate(term = rep(c("Gap", "Explained", "Unexplained"), 2)) |> 
  kableExtra::kable(format = "latex", booktabs = TRUE)

coef(twofold_mims_sens, ci = TRUE) |> 
  filter(coef_type == "explained") |> 
  arrange(desc(coefficient))

coef(twofold_steps_sens, ci = TRUE) |> 
  filter(coef_type == "explained") |> 
  arrange(desc(coefficient))

## supplemental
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



### table: twofold, summary 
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
  mutate(across(c(coefficient, starts_with("x")), ~.x/1000)) |> 
  mutate(term = factor(term, levels = c("(Intercept)", "cat_age_coarse[18,30)", "cat_age_coarse[30,40)", "cat_age_coarse[40,50)",
                                        "cat_age_coarse[50,60)", "cat_age_coarse[60,70)", "cat_age_coarse70+", "cat_bmi_coarseOverweight/Obese",
                                        "cat_bmi_coarseUnderweight/Normal", "cat_raceHispanic", "cat_raceNH Black", "cat_raceNH White", "cat_raceOther", "sed_cent", "light_cent", "mv_cent"),
                       labels = c("Intercept", "Age 18-29", "Age 30-39", "Age 40-49", 
                                  "Age 50-59", "Age 60-69", "Age 70+", "BMI Overweight/Obese", "BMI Underweight/Normal", "Hispanic", 
                                  "Non-Hispanic Black", "Non-Hispanic white", "Other race", "Sedentary time", "Light time", "MVPA time"))) |>
  ggplot(aes(y = term, color = coef_type)) +
  geom_errorbar(aes(x = coefficient, xmin = x2_5_percent, xmax = x97_5_percent), width = .1, position = position_dodge(width = .5)) +
  geom_point(aes(x = coefficient), position = position_dodge(width = .5)) +
  facet_wrap(.~type, scales = "free_x") +
  geom_vline(aes(xintercept = 0), linetype = "dashed") +
  scale_x_continuous(breaks = seq(-2, 2, 0.5)) + 
  labs(x = "Covariate Contribution (x1000 units per day)", y = "") +
  scale_color_manual(values = c("#A50021", "#290AD8"), name = "Component", labels = c("Explained", "Unexplained")) +
  theme(legend.position = "bottom") +
  theme(axis.text = element_text(size = 12))

p_sens = coef(twofold_steps_sens, ci = TRUE) |> 
  as_tibble() |> 
  janitor::clean_names() |> 
  mutate(type = "Steps") |> 
  bind_rows(coef(twofold_mims_sens, ci = TRUE) |> 
              as_tibble() |> 
              janitor::clean_names() |> 
              mutate(type = "MIMS")) |> 
  filter(coef_type %in% c("unexplained", "explained")) |>
  mutate(across(c(coefficient, starts_with("x")), ~.x/1000)) |> 
  mutate(term = factor(term, levels = c("(Intercept)", "cat_age_coarse[18,30)", "cat_age_coarse[30,40)", "cat_age_coarse[40,50)",
                                        "cat_age_coarse[50,60)", "cat_age_coarse[60,70)", "cat_age_coarse70+", "cat_bmi_coarseOverweight/Obese",
                                        "cat_bmi_coarseUnderweight/Normal", "cat_raceHispanic", "cat_raceNH Black", "cat_raceNH White", "cat_raceOther", "sed_cent", "light_cent", "mv_cent"),
                       labels = c("Intercept", "Age 18-29", "Age 30-39", "Age 40-49", 
                                  "Age 50-59", "Age 60-69", "Age 70+", "BMI Overweight/Obese", "BMI Underweight/Normal", "Hispanic", 
                                  "Non-Hispanic Black", "Non-Hispanic white", "Other race", "Sedentary time", "Light time", "MVPA time"))) |>
  ggplot(aes(y = term, color = coef_type)) +
  geom_errorbar(aes(x = coefficient, xmin = x2_5_percent, xmax = x97_5_percent), width = .1, position = position_dodge(width = .5)) +
  geom_point(aes(x = coefficient), position = position_dodge(width = .5)) +
  facet_wrap(.~type, scales = "free_x") +
  geom_vline(aes(xintercept = 0), linetype = "dashed") +
  scale_x_continuous(breaks = seq(-2, 2, 0.5)) + 
  labs(x = "Covariate Contribution (x1000 units per day)", y = "") +
  scale_color_manual(values = c("#A50021", "#290AD8"), name = "Component", labels = c("Explained", "Unexplained")) +
  theme(legend.position = "bottom")  +
  theme(axis.text = element_text(size = 12))

p
p_sens

png(here::here("figures", "twofold_decomp.png"), width = 12, height = 6, units = "in", res = 350)
p_sens
dev.off()

##### 
# secondary: three way summaries 
#### 
summary(threefold_steps)
summary(threefold_steps_sens)
summary(threefold_mims)
summary(threefold_mims_sens)

df_plt =
  coef(threefold_steps_sens, ci = TRUE) |> 
  as_tibble() |> 
  janitor::clean_names() |> 
  mutate(var = "Steps") |> 
  bind_rows(coef(threefold_mims_sens, ci = TRUE) |> 
              as_tibble() |> 
              janitor::clean_names() |> 
              mutate(var = "MIMS"))


p2 = 
  df_plt |> 
  # filter(term != "(Intercept)") |>
  filter(coef_type != "interaction") |>
  mutate(across(c(coefficient, starts_with("x")), ~.x / 1000)) |> 
  mutate(coef_type = factor(coef_type, levels = c("endowments", "coefficients"), labels = c("Endowments", "Coefficients")),
         term = factor(term, levels = c("(Intercept)", "cat_age_coarse[18,30)", "cat_age_coarse[30,40)", "cat_age_coarse[40,50)",
                    "cat_age_coarse[50,60)", "cat_age_coarse[60,70)", "cat_age_coarse70+", "cat_bmi_coarseOverweight/Obese",
                    "cat_bmi_coarseUnderweight/Normal", "cat_raceHispanic", "cat_raceNH Black", "cat_raceNH White", "cat_raceOther", "sed_cent", "light_cent", "mv_cent"),
                       labels = c("Intercept", "Age 18-29", "Age 30-39", "Age 40-49", 
                                  "Age 50-59", "Age 60-69", "Age 70+", "BMI Overweight/Obese", "BMI Underweight/Normal", "Hispanic", 
                                  "Non-Hispanic Black", "Non-Hispanic white", "Other race", "Sedentary time", "Light time", "MVPA time"))) |> 
  ggplot(aes(y = term, color = coef_type)) +
  geom_errorbar(aes(x = coefficient, xmin = x2_5_percent, xmax = x97_5_percent), width = .1, position = position_dodge(width = .5)) +
  geom_point(aes(x = coefficient), position = position_dodge(width = .5)) +
  facet_wrap(.~var, scales = "free_x") +
  geom_vline(aes(xintercept = 0), linetype = "dashed") +
  labs(x = "Covariate Contribution (x1000 units per day)", y = "") +
  scale_x_continuous(breaks = seq(-2, 4, 0.5)) + 
  scale_color_manual(values = c("#A50021", "#290AD8"), name = "Component", labels = c("Endowments", "Coefficients")) +
  theme(legend.position = "bottom") +
  theme(axis.text = element_text(size = 12))


png(here::here("figures", "threefold_decomp.png"), width = 12, height = 8, units = "in", res = 350)
p2
dev.off()


t1 = overall_table(threefold_steps_sens) |> 
  select(term, estimate, pct_of_gap, lb = `2.5%`, ub = `97.5%`) |> 
  mutate(across(c(estimate, lb, ub), ~round(.x, 0)),
         across(c(pct_of_gap), ~round(.x, 1))) |> 
  mutate(type = "Steps")

rownames(t1) <- NULL

t2 = overall_table(threefold_mims_sens) |> 
  select(term, estimate, pct_of_gap, lb = `2.5%`, ub = `97.5%`) |> 
  mutate(across(c(estimate, lb, ub), ~round(.x, 0)),
         across(c(pct_of_gap), ~round(.x, 1))) |> 
  mutate(type = "MIMS")

rownames(t2) <- NULL

bind_rows(t1, t2) |> 
  mutate(ci = glue::glue("({lb}, {ub})")) |> 
  select(type, term, estimate, ci, pct_of_gap) |> 
  kableExtra::kable(format = "latex", booktabs = TRUE)


## supplemental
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

