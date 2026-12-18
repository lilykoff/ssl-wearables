library(oaxaca)
library(tidyverse)
source(here::here("R", "oaxaca_fns.R"))

subj = read_rds(here::here("results", "subj_df_include.rds"))
## get rid of the centering?! 
# potentially center light, sed, mv 
# normalize wets 
df_temp =
  subj |> 
  mutate(male = gender == "Male") |> 
  dplyr::select(steps, male, nhanes_mims, age_in_years_at_screening, body_mass_index_kg_m_2, walmsley_light, walmsley_sed, walmsley_mv,
                weight = full_sample_2_year_mec_exam_weight, 
                psu = masked_variance_pseudo_psu,
                strata = masked_variance_pseudo_stratum) |> 
  mutate(weight = weight / 2, 
                wt_norm = weight / mean(weight)) |> 
  mutate(bmi_cent = body_mass_index_kg_m_2 - mean(body_mass_index_kg_m_2, na.rm = TRUE),
         light_cent = walmsley_light - mean(walmsley_light, na.rm = TRUE),
         sed_cent = walmsley_sed - mean(walmsley_sed, na.rm = TRUE),
         mv_cent = walmsley_mv - mean(walmsley_mv, na.rm = TRUE),
         age_cent = age_in_years_at_screening - mean(age_in_years_at_screening, na.rm = TRUE)) |> 
  drop_na()



# comparison is male minus female 
# group A: male, group B: female
# positive diff means males advantage 
threefold_steps = OaxacaBlinderDecomp(
  # steps ~ age_cent + bmi_cent + walmsley_light + walmsley_sed + walmsley_mv | male,
  # steps ~ age_cent + bmi_cent + light_cent + sed_cent + mv_cent | male,
  steps ~ age_in_years_at_screening + body_mass_index_kg_m_2 + walmsley_sed + walmsley_light + walmsley_mv | male, 
  data = df_temp,
  weights = "wt_norm",
  bootstrap_method = "brr",
  strata = "strata",
  viewpoint_group = FALSE, # meaning viewpoint group is female
  psu = "psu",
  type = "threefold",
  baseline_invariant = TRUE,
  n_bootstraps = 500
)

summary(threefold_steps)
coef(threefold_steps, ci = TRUE)

threefold_mims = OaxacaBlinderDecomp(
  # nhanes_mims ~ age_cent + bmi_cent + walmsley_light + walmsley_sed + walmsley_mv | male,
  # nhanes_mims ~ age_cent + bmi_cent + light_cent + sed_cent + mv_cent | male,
  nhanes_mims ~ age_in_years_at_screening + body_mass_index_kg_m_2 + walmsley_sed + walmsley_light + walmsley_mv | male, 
  data = df_temp,
  weights = "wt_norm",
  bootstrap_method = "brr",
  strata = "strata",
  viewpoint_group = FALSE,
  psu = "psu",
  type = "threefold",
  baseline_invariant = TRUE,
  n_bootstraps = 500
)


summary(threefold_mims)
coef(threefold_mims, ci = TRUE)


df_plt =
  coef(threefold_steps, ci = TRUE) |> 
  as_tibble() |> 
  janitor::clean_names() |> 
  mutate(var = "steps") |> 
  bind_rows(coef(threefold_mims, ci = TRUE) |> 
              as_tibble() |> 
              janitor::clean_names() |> 
              mutate(var = "mims"))

# endowments: (X_m - X_f) * beta_f
# coefficients: X_f * (beta_m - beta_f)
# intxn: (X_m - X_f) * (beta_m - beta_f) 

df_plt |> 
  filter(term != "(Intercept)") |>
  filter(coef_type != "interaction") |>
  mutate(coef_type = factor(coef_type, levels = c("endowments", "coefficients"), labels = c("Endowments", "Coefficients")),
         term = factor(term, levels = c("age_cent", "bmi_cent", "sed_cent", "light_cent", "mv_cent"),
                       labels = c("Age, yr", "BMI, kg/m2", "Sedentary time", 
                                  "Light time", "MVPA time"))) |> 
  ggplot(aes(y = term, color = var)) +
  geom_errorbar(aes(x = coefficient, xmin = x2_5_percent, xmax = x97_5_percent), width = .1, position = position_dodge(width = .25)) +
  geom_point(aes(x = coefficient), position = position_dodge(width = .25)) +
  facet_wrap(.~coef_type, scales = "free_x") +
  geom_vline(aes(xintercept = 0), linetype = "dashed") +
  labs(x = "Coefficient", y = "") +
  scale_color_manual(values = c("#A50021", "#290AD8"), name = "Model", labels = c("MIMS", "Steps")) +
  theme_light() +
  theme(legend.position = "bottom") 

df_plt |> 
  filter(term != "(Intercept)") |>
  filter(coef_type != "interaction") |>
  mutate(coef_type = factor(coef_type, levels = c("endowments", "coefficients"), labels = c("Endowments", "Coefficients")),
         term = factor(term, levels = c("age_in_years_at_screening", "body_mass_index_kg_m_2", "walmsley_sed", "walmsley_light", "walmsley_mv"),
                       labels = c("Age, yr", "BMI, kg/m2", "Sedentary time",
                                  "Light time", "MVPA time"))) |>
  ggplot(aes(y = term, color = var)) +
  geom_errorbar(aes(x = coefficient, xmin = x2_5_percent, xmax = x97_5_percent), width = .1, position = position_dodge(width = .25)) +
  geom_point(aes(x = coefficient), position = position_dodge(width = .25)) +
  facet_wrap(.~coef_type, scales = "free_x") +
  geom_vline(aes(xintercept = 0), linetype = "dashed") +
  labs(x = "Coefficient", y = "") +
  scale_color_manual(values = c("#A50021", "#290AD8"), name = "Model", labels = c("MIMS", "Steps")) +
  theme_light() +
  theme(legend.position = "bottom") 




### making conclusions 
### coefficients 
# each point: contribution to male minus female gap in outcome units (male-female slope difference * female average) 
# steps, light males get more steps per minute in light activity 
# mims, light: females get more MIMS per minute in light activity
# mims, age and BMI -- males have steeper decline in MIMS associated with increase in age and BMI than females

## endowments: part of gap explained by men and women differing in average level for a variable 
# beta fs: 
# coef(threefold_mims)$endowments / threefold_mims$varlevel$EX_gap
# coef(threefold_steps)$endowments / threefold_steps$varlevel$EX_gap
# rownames(threefold_mims$varlevel)
beta_f = tibble(var = rownames(threefold_mims$varlevel),
                mims_betaf =coef(threefold_mims)$endowments / threefold_mims$varlevel$EX_gap,
                steps_betaf = coef(threefold_steps)$endowments / threefold_steps$varlevel$EX_gap,
                exgap = threefold_steps$varlevel$EX_gap,
                endow_mims = coef(threefold_mims)$endowments,
                endow_steps = coef(threefold_steps)$endowments)
beta_f

# MVPA: men have ~17 more minutes, which leads to ~+880 steps and ~+470 MIMS 
# light: men have fewer light minutes, leading to fewer steps and fewer MIMS 
# small diffferences in age, BMI, sedentary 

# for steps, men get more from more MVPA (endowments, ~700 steps), and more positive slope for light time (coefficients; 1100 steps)
# for MIMS: men get more MVPA (endowments, +400), but less positive slope for sedentary and light time (coefficients; -900), which overwhelms the MVPA 

# overall gap (male - female): steps ≈ +1660, MIMS ≈ -400
# steps: explained (endowments) ≈ +730, driven by MVPA (+880) partly offset by fewer
#   light minutes (-200); unexplained (coefficients) ≈ +1060, driven by males' larger
#   steps-per-light-minute slope; interaction small (-130)
# MIMS: explained ≈ +390 (MVPA +470, age +125, light -270), but unexplained ≈ -900
#   (females' larger MIMS per minute of light, age, and BMI more than offsets it, so the gap reverses (females higher
#   overall, ≈ -400)


df_temp =
  subj |> 
  mutate(male = gender == "Male") |> 
  dplyr::select(steps, nhanes_mims, male, cat_age, cat_bmi, cat_race,
                weight = wt_4yr, walmsley_light, walmsley_sed, walmsley_mv,
                psu = masked_variance_pseudo_psu,
                strata = masked_variance_pseudo_stratum) |> 
  mutate(light_cent = walmsley_light - mean(walmsley_light, na.rm = TRUE),
         sed_cent = walmsley_sed - mean(walmsley_sed, na.rm = TRUE),
         mv_cent = walmsley_mv - mean(walmsley_mv, na.rm = TRUE)) |> 
  drop_na()



# comparison is male minus female 
# group A: male, group B: female
# positive diff means males advantage 
threefold_steps = OaxacaBlinderDecomp(
  steps ~ cat_age + cat_bmi + cat_race + walmsley_sed + walmsley_light + walmsley_mv | male, 
  data = df_temp,
  weights = "weight",
  bootstrap_method = "brr",
  strata = "strata",
  viewpoint_group = FALSE, # meaning viewpoint group is female
  psu = "psu",
  type = "threefold",
  baseline_invariant = TRUE,
  n_bootstraps = 500
)


summary(threefold_steps)
coef(threefold_steps, ci = TRUE)

threefold_mims = OaxacaBlinderDecomp(
  nhanes_mims ~ cat_age + cat_bmi + cat_race + walmsley_sed + walmsley_light + walmsley_mv | male, 
  data = df_temp,
  weights = "weight",
  bootstrap_method = "brr",
  strata = "strata",
  viewpoint_group = FALSE,
  psu = "psu",
  type = "threefold",
  baseline_invariant = TRUE,
  n_bootstraps = 500
)


summary(threefold_mims)
coef(threefold_mims, ci = TRUE)


df_plt =
  coef(threefold_steps, ci = TRUE) |> 
  as_tibble() |> 
  janitor::clean_names() |> 
  mutate(var = "steps") |> 
  bind_rows(coef(threefold_mims, ci = TRUE) |> 
              as_tibble() |> 
              janitor::clean_names() |> 
              mutate(var = "mims"))

# endowments: (X_m - X_f) * beta_f
# coefficients: X_f * (beta_m - beta_f)
# intxn: (X_m - X_f) * (beta_m - beta_f) 

df_plt |> 
  filter(term != "(Intercept)") |>
  filter(coef_type != "interaction") |>
  mutate(coef_type = factor(coef_type, levels = c("endowments", "coefficients"), labels = c("Endowments", "Coefficients"))) |> 
         # term = factor(term, levels = c("age_cent", "bmi_cent", "sed_cent", "light_cent", "mv_cent"),
         #               labels = c("Age, yr", "BMI, kg/m2", "Sedentary time", 
         #                          "Light time", "MVPA time"))) |> 
  ggplot(aes(y = term, color = var)) +
  geom_errorbar(aes(x = coefficient, xmin = x2_5_percent, xmax = x97_5_percent), width = .1, position = position_dodge(width = .25)) +
  geom_point(aes(x = coefficient), position = position_dodge(width = .25)) +
  facet_wrap(.~coef_type, scales = "free_x") +
  geom_vline(aes(xintercept = 0), linetype = "dashed") +
  labs(x = "Coefficient", y = "") +
  scale_color_manual(values = c("#A50021", "#290AD8"), name = "Model", labels = c("MIMS", "Steps")) +
  theme_light() +
  theme(legend.position = "bottom") 

df_plt |> 
  filter(term != "(Intercept)") |>
  filter(coef_type != "interaction") |>
  mutate(coef_type = factor(coef_type, levels = c("endowments", "coefficients"), labels = c("Endowments", "Coefficients")),
         term = factor(term, levels = c("age_in_years_at_screening", "body_mass_index_kg_m_2", "walmsley_sed", "walmsley_light", "walmsley_mv"),
                       labels = c("Age, yr", "BMI, kg/m2", "Sedentary time",
                                  "Light time", "MVPA time"))) |>
  ggplot(aes(y = term, color = var)) +
  geom_errorbar(aes(x = coefficient, xmin = x2_5_percent, xmax = x97_5_percent), width = .1, position = position_dodge(width = .25)) +
  geom_point(aes(x = coefficient), position = position_dodge(width = .25)) +
  facet_wrap(.~coef_type, scales = "free_x") +
  geom_vline(aes(xintercept = 0), linetype = "dashed") +
  labs(x = "Coefficient", y = "") +
  scale_color_manual(values = c("#A50021", "#290AD8"), name = "Model", labels = c("MIMS", "Steps")) +
  theme_light() +
  theme(legend.position = "bottom") 


## twofold
twofold_steps = OaxacaBlinderDecomp(
  steps ~ cat_age + cat_bmi + cat_race + walmsley_sed + walmsley_light + walmsley_mv | male, 
  data = df_temp,
  weights = "weight",
  bootstrap_method = "brr",
  strata = "strata",
  viewpoint_group = FALSE, # meaning viewpoint group is female
  psu = "psu",
  type = "twofold",
  baseline_invariant = TRUE,
  n_bootstraps = 500
)

twofold_mims = OaxacaBlinderDecomp(
  nhanes_mims ~ cat_age + cat_bmi + cat_race + walmsley_sed + walmsley_light + walmsley_mv | male, 
  data = df_temp,
  weights = "weight",
  bootstrap_method = "brr",
  strata = "strata",
  viewpoint_group = FALSE, # meaning viewpoint group is female
  psu = "psu",
  type = "twofold",
  baseline_invariant = TRUE,
  n_bootstraps = 500
)

# plot explained vs unexplained

summary(twofold_steps)
coef(twofold_steps, ci = TRUE)

coef(twofold_steps, ci = TRUE) |> 
  as_tibble() |> 
  janitor::clean_names() |> 
  filter(coef_type %in% c("explained", "unexplained")) |> 
  ggplot(aes(y = term)) +
  geom_errorbar(aes(x = coefficient, xmin = x2_5_percent, xmax = x97_5_percent), width = .1, position = position_dodge(width = .25)) +
  geom_point(aes(x = coefficient), position = position_dodge(width = .25)) +
  facet_wrap(.~coef_type, scales = "free_x") +
  geom_vline(aes(xintercept = 0), linetype = "dashed") +
  labs(x = "Coefficient", y = "") 
  scale_color_manual(values = c("#A50021", "#290AD8"), name = "Model", labels = c("MIMS", "Steps")) +
  theme_light() +
  theme(legend.position = "bottom") 

  coef(twofold_mims, ci = TRUE) |> 
    as_tibble() |> 
    janitor::clean_names() |> 
    filter(coef_type %in% c("explained", "unexplained")) |> 
    ggplot(aes(y = term)) +
    geom_errorbar(aes(x = coefficient, xmin = x2_5_percent, xmax = x97_5_percent), width = .1, position = position_dodge(width = .25)) +
    geom_point(aes(x = coefficient), position = position_dodge(width = .25)) +
    facet_wrap(.~coef_type, scales = "free_x") +
    geom_vline(aes(xintercept = 0), linetype = "dashed") +
    labs(x = "Coefficient", y = "") 
  scale_color_manual(values = c("#A50021", "#290AD8"), name = "Model", labels = c("MIMS", "Steps")) +
    theme_light() +
    theme(legend.position = "bottom") 
  
  
coef(twofold_steps, ci = TRUE) |> 
  as_tibble() |> 
  janitor::clean_names() |> 
  filter(coef_type %in% c("explained", "unexplained")) |> 
  ggplot(aes(y = term)) +
  geom_errorbar(aes(x = coefficient, xmin = x2_5_percent, xmax = x97_5_percent), width = .1, position = position_dodge(width = .25)) +
  geom_point(aes(x = coefficient), position = position_dodge(width = .25)) +
  facet_wrap(.~coef_type, scales = "free_x") +
  geom_vline(aes(xintercept = 0), linetype = "dashed") +
  labs(x = "Coefficient", y = "") 
  scale_color_manual(values = c("#A50021", "#290AD8"), name = "Model", labels = c("MIMS", "Steps")) +
  theme_light() +
  theme(legend.position = "bottom") 

  
coef(twofold_mims, ci = TRUE) |> 
  as_tibble() |> 
  janitor::clean_names() |> 
  filter(!(coef_type %in% c("explained", "unexplained"))) |> 
  group_by(term) |> 
  mutate(mp = min(pval)) |> 
  ungroup() |> 
  filter(mp < .05) |> 
  ggplot(aes(y = coef_type, color = coef_type)) +
  geom_errorbar(aes(x = coefficient, xmin = x2_5_percent, xmax = x97_5_percent), width = .1, position = position_dodge(width = .25)) +
  geom_point(aes(x = coefficient), position = position_dodge(width = .25)) +
  facet_wrap(.~term, ncol = 1) +
  geom_vline(aes(xintercept = 0), linetype = "dashed") +
  labs(x = "Coefficient", y = "") 
  

