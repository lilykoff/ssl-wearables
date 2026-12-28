### ac_helpers.R
### Daily activity counts (AC) total and by ActiNet state,


library(readr)
library(dplyr)

# Read a wide 1440 file (SEQN, PAXDAYM, PAXDAYWM, min_0001..min_1440) in chunks,
# keeping only rows in valid_key. Returns list(key, mat) with rows in the order of valid_key.
read_valid_wide = function(path, valid_key, min_type = c("double", "logical", "character"),
                           chunk_size = 5000) {
  min_type = match.arg(min_type)
  ct = switch(min_type,
              double = col_double(), logical = col_logical(), character = col_character())
  key_str = paste(valid_key$SEQN, valid_key$PAXDAYM, sep = "_")

  cb = function(x, pos) {
    x |>
      mutate(SEQN = as.character(SEQN)) |>
      filter(paste(SEQN, PAXDAYM, sep = "_") %in% key_str)
  }
  d = read_csv_chunked(
    path,
    callback = DataFrameCallback$new(cb),
    chunk_size = chunk_size,
    col_types = cols(.default = ct, SEQN = col_character(),
                     PAXDAYM = col_integer(), PAXDAYWM = col_integer()),
    progress = FALSE
  )
  idx = match(key_str, paste(d$SEQN, d$PAXDAYM, sep = "_"))
  if (anyNA(idx)) {
    stop(sum(is.na(idx)), " valid days missing from ", basename(path))
  }
  d = d[idx, ]
  mat = as.matrix(d[, grep("^min_", names(d))])
  list(key = d[, c("SEQN", "PAXDAYM")], mat = mat)
}

# state_dir: folder with the ActiNet wide label files
make_ac_daily = function(valid_key,
                         data_dir = here::here("data"),
                         res_dir = here::here("results"),
                         cache = here::here("results", "ac_daily.rds"),
                         force = FALSE) {
  if (!force && file.exists(cache)) {
    out = readRDS(cache)
    if (identical(out$key_check, nrow(valid_key))) return(out$daily)
  }
  valid_key = valid_key |> mutate(SEQN = as.character(SEQN)) |> distinct(SEQN, PAXDAYM)

  ac    = read_valid_wide(file.path(data_dir, "nhanes_AC.csv.xz"), valid_key, "double")
  wear  = read_valid_wide(file.path(data_dir, "nhanes_PAXPREDM.csv.xz"), valid_key, "double")
  flags = read_valid_wide(file.path(data_dir, "nhanes_flags.csv.xz"), valid_key, "logical")
  st0   = read_valid_wide(file.path(res_dir, "nhanes_1440_actinet.csv.gz"), valid_key, "character")
  st3   = read_valid_wide(file.path(res_dir, "nhanes_1440_actinet_mod.csv.gz"), valid_key, "character")

  # all files were re-ordered to valid_key already; assert identical shape
  stopifnot(identical(dim(ac$mat), dim(wear$mat)), identical(dim(ac$mat), dim(flags$mat)),
            identical(dim(ac$mat), dim(st0$mat)), identical(dim(ac$mat), dim(st3$mat)),
            identical(colnames(ac$mat), colnames(wear$mat)),
            identical(colnames(ac$mat), colnames(st0$mat)))

  m = ac$mat
  m[(wear$mat == 3) %in% TRUE | flags$mat %in% TRUE] <- NA_real_
  rm(wear, flags); gc(verbose = FALSE)
  # lm = log10(m + 1)

  state_sum = function(x, st, s) {
    x[is.na(st) | st != s] <- NA_real_
    rowSums(x, na.rm = TRUE)
  }

  out = valid_key |>
    mutate(ac = rowSums(m, na.rm = TRUE))
           # log_ac = rowSums(lm, na.rm = TRUE))
  for (s in c("sed", "light", "mv")) {
    out[[paste0("ac_", s)]]        = state_sum(m,  st0$mat, s)
    # out[[paste0("logac_", s)]]     = state_sum(lm, st0$mat, s)
    out[[paste0("ac_", s, "_mod")]]    = state_sum(m,  st3$mat, s)
    # out[[paste0("logac_", s, "_mod")]] = state_sum(lm, st3$mat, s)
  }
  write_rds(list(daily = out, key_check = nrow(valid_key)), cache)
  out
}
