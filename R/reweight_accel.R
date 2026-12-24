### reweight_accel.R
### Post-stratification adjustment of the NHANES MEC exam weights for
### accelerometer non-participation / exclusion.
###
### Adapted from rnhanesdata::reweight_accel(), which is hard-coded to the
### 2003-2006 waves. Here the "full" population is every adult in the
### 2011-2014 MEC-examined sample (covars), and the "retained" population is
### the analytic sample (>= 3 valid days).
###
### Within each cell of  cycle x gender x race x age category  we multiply the
### 2-year MEC weight by
###     (sum of MEC weights, all MEC-examined adults in cell) /
###     (sum of MEC weights, analytic sample in cell)
### so that the weighted analytic sample reproduces the weighted MEC-examined
### adult population in every cell.

library(dplyr)

make_race_cat = function(x) {
  factor(
    case_when(
      x == "Non-Hispanic White" ~ "NH White",
      x == "Non-Hispanic Black" ~ "NH Black",
      x %in% c("Other Hispanic", "Mexican American") ~ "Hispanic",
      .default = "Other"
    ),
    levels = c("NH White", "NH Black", "Hispanic", "Other")
  )
}

#' @param analytic data frame of retained subjects. Needs SEQN, data_release_cycle,
#'   gender, race_hispanic_origin, age_in_years_at_screening,
#'   full_sample_2_year_mec_exam_weight.
#' @param full data frame of ALL MEC-examined subjects (same columns). Must
#'   contain every SEQN in `analytic`.
#' @param age_breaks breakpoints for the age cells. Default collapses 70+ (the
#'   80+ cells are small: min analytic n = 5 with the finer split).
#' @param min_age adults only.
#' @return `analytic` with new columns:
#'   wt_2yr_unadj, wt_2yr_adj, adj_factor, wt_4yr_unadj, wt_4yr_unadj_norm,
#'   wt_4yr_adj, wt_4yr_adj_norm
reweight_accel = function(analytic,
                          full,
                          age_breaks = c(18, 30, 40, 50, 60, 70, Inf),
                          min_age = 18,
                          verbose = TRUE) {
  wt = "full_sample_2_year_mec_exam_weight"
  stopifnot(all(analytic$SEQN %in% full$SEQN),
            !anyDuplicated(analytic$SEQN),
            !anyDuplicated(full$SEQN))

  prep = function(d) {
    d |>
      filter(age_in_years_at_screening >= min_age) |>
      mutate(
        .cycle = data_release_cycle,
        .gender = gender,
        .race = make_race_cat(race_hispanic_origin),
        .age = cut(age_in_years_at_screening, breaks = age_breaks,
                   include.lowest = TRUE, right = FALSE),
        .wt = .data[[wt]]
      )
  }
  full_p = prep(full)
  ana_p  = prep(analytic)

  cells_full = full_p |>
    group_by(.cycle, .gender, .race, .age) |>
    summarize(wt_full = sum(.wt), n_full = n(), .groups = "drop")

  cells_ana = ana_p |>
    group_by(.cycle, .gender, .race, .age) |>
    summarize(wt_ret = sum(.wt), n_ret = n(), .groups = "drop")

  cells = cells_full |>
    left_join(cells_ana, by = c(".cycle", ".gender", ".race", ".age")) |>
    mutate(across(c(wt_ret, n_ret), ~coalesce(.x, 0)),
           adj_factor = if_else(wt_ret > 0, wt_full / wt_ret, NA_real_))

  # An empty analytic cell with positive population weight cannot be fixed by
  # this method (nobody to up-weight). Stop so that it is handled deliberately.
  bad = cells |> filter(wt_full > 0, is.na(adj_factor))
  if (nrow(bad) > 0) {
    print(bad)
    stop("Empty analytic cells with positive population weight; coarsen `age_breaks` (or race).")
  }

  # cells with zero population weight and no analytic weight: nothing to adjust
  cells = cells |> mutate(adj_factor = coalesce(adj_factor, 1))

  if (verbose) {
    cat("\n--- reweight_accel diagnostics ---\n")
    cat("cells:", nrow(cells), "| min analytic n per cell:", min(cells$n_ret),
        "| analytic n:", nrow(ana_p), "of", nrow(full_p), "MEC-examined adults\n")
    cat("adjustment factor summary (cells with weight > 0):\n")
    print(summary(cells$adj_factor[cells$wt_full > 0]))
    cat("smallest cells:\n")
    print(cells |> arrange(n_ret) |> slice_head(n = 5) |>
            select(.cycle, .gender, .race, .age, n_full, n_ret, adj_factor))
  }

  out = ana_p |>
    left_join(cells |> select(.cycle, .gender, .race, .age, adj_factor),
              by = c(".cycle", ".gender", ".race", ".age")) |>
    mutate(
      wt_2yr_unadj = .wt,
      wt_2yr_adj = .wt * adj_factor,
      wt_4yr_unadj = wt_2yr_unadj / 2,
      wt_4yr_unadj_norm = wt_4yr_unadj / mean(wt_4yr_unadj),
      wt_4yr_adj = wt_2yr_adj / 2,
      wt_4yr_adj_norm = wt_4yr_adj / mean(wt_4yr_adj)
    ) |>
    select(-starts_with("."))

  # Sanity checks: weighted totals by cell now match the full population
  chk = out |>
    mutate(.cycle = data_release_cycle) |>
    group_by(.cycle) |>
    summarize(adj_total = sum(wt_2yr_adj), .groups = "drop") |>
    left_join(full_p |> group_by(.cycle) |> summarize(full_total = sum(.wt), .groups = "drop"),
              by = ".cycle")
  stopifnot(isTRUE(all.equal(chk$adj_total, chk$full_total)))

  # Anyone in `analytic` younger than min_age was dropped by prep(); warn.
  if (nrow(out) != nrow(analytic)) {
    warning("`analytic` contained subjects younger than min_age; they were dropped.")
  }
  out
}
