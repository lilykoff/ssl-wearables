library(tidyverse)
library(patchwork)
library(survey)
dir.create(here::here("tables"), showWarnings = FALSE)
rm(list = ls())
theme_set(theme_light(base_size = 14))
## none of this depends on actinet, sensitivity result decision not needed

subj = read_rds(here::here("results", "subj_df_include.rds"))
# check sample size
with(subj, table(cat_age, cat_race, cat_bmi))
with(subj, table(cat_age_coarse, cat_race, cat_bmi_coarse)) # smallest cell is n = 35

# adjust for interpretability 
subj = 
  subj |> 
  mutate(nhanes_mims = nhanes_mims / 1000,
         steps = steps / 1000,
         ac = ac / 100000)

svy_df = svydesign(data=subj, id=~masked_variance_pseudo_psu, strata=~masked_variance_pseudo_stratum,
                   weights=~wt_4yr_norm, nest=TRUE)   

## models: same covariates for every outcome
rhs = "gender + cat_age_coarse + cat_race + cat_bmi_coarse"
fit_outcome = function(y) svyglm(as.formula(paste(y, "~", rhs)), design = svy_df)

model_steps  = fit_outcome("steps")
model_mims   = fit_outcome("nhanes_mims")
model_ac     = fit_outcome("ac")

# for making nice plots
term_labels = c("genderMale" = "Male",
                "cat_age_coarse[30,40)" = "30-39",
                "cat_age_coarse[40,50)" = "40-49",
                "cat_age_coarse[50,60)" = "50-59",
                "cat_age_coarse[60,70)" = "60-69",
                "cat_age_coarse70+" = "70+",
                "cat_raceNH Black" = "NH Black",
                "cat_raceHispanic" = "Hispanic",
                "cat_raceOther" = "Other race",
                "cat_bmi_coarseOverweight/Obese" = "Overweight/Obese")

# coefficient plot; `scale` = divisor so the axis reads in readable units
coef_plot = function(model, title,xlab_units = "x1000") {
  tt = broom::tidy(model, conf.int = TRUE) |> 
    filter(term != "(Intercept)")
  stopifnot(all(tt$term %in% names(term_labels)))
  tt |> 
    mutate(category = case_when(
      grepl("age", term) ~ "age",
      grepl("bmi", term) ~ "bmi",
      grepl("race", term) ~ "race",
      .default = "gender"
    ),
    term_name = factor(unname(term_labels[term]), levels = unname(term_labels))) |> 
    # across(c(estimate, conf.low, conf.high), ~ .x / scale)) |> 
    ggplot(aes(x = estimate, y = term_name, color = category)) +
    geom_point(size = 2) + 
    geom_errorbar(aes(xmin = conf.low, xmax = conf.high), linewidth = 1.1, width = 0) +
    geom_vline(aes(xintercept = 0), linetype = "dashed") +
    labs(x = paste0("Coefficient Estimate and 95% CI (", xlab_units, ")"), y = "Term", 
         title = paste0(title)) +
    theme(legend.position = "none") +
    scale_color_manual(values = c("age" = "#19B2FFFF", "bmi" = "#FF7F00FF", 
                                  "gender" = "#654CFFFF", "race" = "#E51932FF"))
}

# paletteer_d("colorBlindness::PairedColor12Steps")


p_steps  = coef_plot(model_steps, "Steps"); p_steps
p_mims   = coef_plot(model_mims, "MIMS"); p_mims
p_ac     = coef_plot(model_ac, "Activity Counts", xlab_units = "x100,000"); p_ac

p_ac = p_ac  + labs(x = expression("Coefficient Estimate and 95% CI (x10"^5*")"))
# for (m in list(model_steps, model_mims, model_ac)) print(broom::tidy(m, conf.int = TRUE))

png(here::here("figures", "linear_regs.png"), width = 12, height = 6, units = "in", res = 350)
p_steps + p_mims + p_ac + plot_annotation(tag_levels = "A") + plot_layout(axes = "collect")
dev.off()


cov_labels = c("Male", 
               "Age 30-39", "Age 40-49", 
               "Age 50-59", "Age 60-69", "Age 70+", 
               "Non-Hispanic Black", "Hispanic", "Other race",
               "BMI Overweight/Obese")

stargazer::stargazer(model_steps, model_mims, model_ac, single.row = TRUE, digits = 1, ci = TRUE,
                     font.size = "small", 
                     dep.var.labels.include = FALSE,
                     column.labels = c("Steps", "MIMS", "AC"),
                     covariate.labels = cov_labels,
                     out = here::here("tables", "linear_regs_mims_steps_ac.tex"))


