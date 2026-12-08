library(dplyr)
force = FALSE
path = "/project/koffman_project/ssl-wearables"
source(here::here(path, "utils.R"))

ifold = get_fold() 


nh_path = "/project/koffman_project/nhanes_80hz/data/summary_min"
walmsley_files = list.files(
  here::here(path, "data", "nhanes_pred", "walmsley_w30"),
  full.names = TRUE,
  pattern = "csv",
  recursive = TRUE
)

willett_files = list.files(
  here::here(path, "data", "nhanes_pred", "willetts_w30"),
  full.names = TRUE,
  pattern = "csv",
  recursive = TRUE
)

summary_min_g = list.files(here::here(nh_path, "pax_g"),
                               full.names = TRUE,
                               recursive = TRUE)
summary_min_h = list.files(here::here(nh_path, "pax_h"),
                           full.names = TRUE,
                           recursive = TRUE)
walmsley_files %>% length()
willett_files %>% length()
c(summary_min_g, summary_min_h) %>% length()

smin_ids =  sub("\\.csv\\.gz.*", "", 
                basename(c(summary_min_g, summary_min_h)))

har_ids = sub("\\.csv\\.gz.*", "", 
                  basename(walmsley_files))

smin_ids[which(!(smin_ids %in% har_ids))]
### INVESTIGATE "83519"
har_ids[which(!(har_ids %in% smin_ids))]


filenames_df = tibble(walmsley = walmsley_files,
                      seqn = sub("\\.csv\\.gz.*", "", basename(walmsley)),
                      wave = sub(".*walmsley_w30\\/(.+)\\/.*", "\\1", walmsley),
                      willett = here::here(path, "data", "nhanes_pred", 
                                           "willetts_w30", wave, paste0(seqn, ".csv.gz")),
                      smin = here::here(nh_path, wave, paste0(seqn, ".csv.gz"))) %>% 
  select(seqn, wave, everything())

filenames_df = 
  filenames_df %>% 
  mutate(fold = rep(1:200, each = ceiling(nrow(filenames_df)/200))[1:nrow(filenames_df)])
 
filenames_df |> 
  filter(seqn %in% c("75416", "74344", "77693", "63656", "64736", "70181")) |> 
  pull(fold)
df_temp = 
  filenames_df %>% 
  filter(fold == ifold) 

# filenames_df
# row = 1

join_and_write = function(row, data){
  temp = data[row, ]
  out = here::here(path, "results", "nhanes_joined", temp$wave, paste0(temp$seqn, ".csv.gz"))
  if (!dir.exists(dirname(out))) dir.create(dirname(out), recursive = TRUE, showWarnings = FALSE)
  if (!file.exists(out) || force) {
    if (all(file.exists(temp$willett, temp$smin, temp$walmsley))) {
      x = try({
        wa = readr::read_csv(temp$walmsley) %>% 
          janitor::clean_names() %>% 
          rename_with(.cols = -c(seqn, minute), ~paste0(.x, "_walmsley"))
        
        wl = readr::read_csv(temp$willett) %>% 
          janitor::clean_names() %>% 
          rename_with(.cols = -c(seqn, minute), ~paste0(.x, "_willetts"))
        
        smin = readr::read_csv(temp$smin) %>% 
          select(SEQN, PAXDAYM, PAXDAYWM, PAXAISMM, PAXMTSM,
                 PAXQFM, PAXFLGSM, PAXPREDM, minute, scssl_steps)
        
        joined_wa_wl = full_join(wa, wl, by = c("seqn", "minute"))
        
        joined_nh = full_join(joined_wa_wl, smin, by = join_by(seqn == SEQN, minute == minute))
        
        readr::write_csv(joined_nh, out) 
      })
      rm(x)
    }
  }
}

purrr::walk(.x = 1:nrow(df_temp), .f = join_and_write, data = df_temp)

