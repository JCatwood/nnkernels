library(jsonlite)
library(dplyr)
library(purrr)
library(tidyr)
library(knitr)
library(kableExtra)
library(ggplot2)

model_order <- c("VGP_MT", "VGP_SM", "VGP_DTSM", "NeuVec", "NeuVec_AK", "NeuVec_AB", "SPGP", "VGP_true")
kernel_sim_include <- c("MT15", "RangeNS", "Periodic", "DTMT15")
model_labels <- c(
  VGP_MT = "MT15",
  VGP_SM = "SM",
  VGP_DTSM = "DTSM",
  NeuVec = "NeuVec",
  NeuVec_AK = "NeuVec-AK",
  NeuVec_AB = "NeuVec-AB",
  SPGP = "SPGP",
  VGP_true = "True"
)
kernel_sim_labels <- c(
  MT15 = "MT15",
  RangeNS = "RangeNS",
  Periodic = "Periodic",
  DTMT15 = "DTMT15"
)
# Usage:  Rscript process_sim_rslt.R [results] [plot dir]
# Works from any directory (typically run from R/). By default it reads every JSON file in
# <repo>/results/runs/ (one record per file, written by `python -m neuvec_exp.run`) and writes
# the plots to <repo>/results/plots/. `results` may also be another folder of JSON files or a
# text file with one JSON record per line (see `python -m neuvec_exp.collect`).
args <- commandArgs(trailingOnly = TRUE)
script_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
script_dir <- if (length(script_arg) > 0) {
  dirname(normalizePath(sub("^--file=", "", script_arg[1])))
} else if (basename(getwd()) == "R") {  # interactive session started in R/
  getwd()
} else {
  file.path(getwd(), "R")
}
repo_root <- normalizePath(file.path(script_dir, ".."), mustWork = FALSE)
input_path <- if (length(args) >= 1) args[1] else file.path(repo_root, "results", "runs")
plot_dir <- if (length(args) >= 2) args[2] else file.path(repo_root, "results", "plots")
dir.create(plot_dir, showWarnings = FALSE, recursive = TRUE)

# Keep the scalar fields only (drop `model_specs`, the `run` provenance section, ...)
clean_record <- function(obj) {
  obj[vapply(obj, function(v) is.atomic(v) && length(v) == 1, logical(1))]
}
if (dir.exists(input_path)) {
  files <- sort(list.files(input_path, pattern = "\\.json$", full.names = TRUE))
  if (length(files) == 0) stop("No .json files found in ", input_path)
  json_list <- lapply(files, function(f) clean_record(fromJSON(f, simplifyVector = TRUE)))
} else {
  lines <- readLines(input_path)
  lines <- lines[nzchar(lines)]
  json_list <- lapply(lines, function(x) clean_record(fromJSON(x, simplifyVector = TRUE)))
}
# Convert each to data frame
df_list <- lapply(json_list, function(x) {
  as.data.frame(x, stringsAsFactors = FALSE)
})
# Bind rows, filling missing columns with NA
df_all <- bind_rows(df_list) %>%
  mutate(model = factor(model, levels = model_order)) %>%
  mutate(model_label = unname(model_labels[as.character(model)]))

# simulation table -----------------------------
# One row per (kernel, model, m): the lowest seed (the headline run, seed 123) is kept
cleaned_sim_rslt = df_all %>% filter(data_type == "simulation") %>% 
  arrange(seed) %>%
  distinct(kernel_sim, model, m, .keep_all = TRUE)
## table at m = 30 -----------------------------
df = cleaned_sim_rslt %>% filter(m == 30) %>% 
  filter(kernel_sim %in% kernel_sim_include) %>% select(kernel_sim, model_label, NLL, MSE)
df_table <- df %>%
  pivot_wider(
    id_cols = kernel_sim,
    names_from = model_label,
    values_from = c(MSE, NLL),
    names_glue = "{model_label}_{.value}"
  ) %>%
  arrange(kernel_sim) %>%
  mutate(kernel_sim = kernel_sim_labels[kernel_sim])
## find the cell to make bold ----------------
comparison_models <- c("MT15", "SM", "DTSM", "NeuVec")
mse_cols <- paste0(comparison_models, "_MSE")
nll_cols <- paste0(comparison_models, "_NLL")
format_bold <- function(x, best) {
  ifelse(
    is.na(x), "",
    ifelse(
      abs(x - best) < 1e-10,
      paste0("\\textbf{", sprintf("%.3f", x), "}"),
      sprintf("%.3f", x)
    )
  )
}
df_table = df_table %>% rowwise() %>%
  mutate(
    best_MSE = min(c_across(all_of(mse_cols)), na.rm = TRUE),
    best_NLL = min(c_across(all_of(nll_cols)), na.rm = TRUE)
  ) %>%
  ungroup()
for (col in mse_cols) {
  df_table[[col]] <- format_bold(df_table[[col]], df_table$best_MSE)
}
for (col in nll_cols) {
  df_table[[col]] <- format_bold(df_table[[col]], df_table$best_NLL)
}
df_table <- df_table %>%
  select(-best_MSE, -best_NLL)
## output latex table -------------------------
df_table <- df_table[, c("kernel_sim", paste0(model_labels, "_MSE"), paste0(model_labels, "_NLL"))]
colnames(df_table) <- c(
  "Kernel",
  rep(model_labels, 2)
)
latex_table <- df_table %>%
  kable(
    format = "latex",
    booktabs = TRUE,
    digits = 3,
    escape = FALSE,
    caption = "Prediction accuracy by simulation kernel and model."
  ) %>%
  add_header_above(c(" " = 1, "MSE" = 5, "NLL" = 5))
cat(latex_table)

# simulation figure -----------------------------
# One row per (kernel, model, m): the lowest seed (the headline run, seed 123) is kept
cleaned_sim_rslt = df_all %>% filter(data_type == "simulation") %>% 
  arrange(seed) %>%
  distinct(kernel_sim, model, m, .keep_all = TRUE)
comparison_models <- c("MT15", "SM", "DTSM", "NeuVec")
df = cleaned_sim_rslt %>% filter(kernel_sim %in% kernel_sim_include) %>% 
  filter(model_label %in% comparison_models) %>%
  select(kernel_sim, model_label, m, NLL, MSE)
df <- df %>%
  mutate(
    kernel_sim = kernel_sim_labels[as.character(kernel_sim)],
    kernel_sim = factor(kernel_sim, levels = kernel_sim_labels),
    model_label = factor(model_label, levels = comparison_models)
  )
m_breaks <- sort(unique(df$m))
p_mse <- ggplot(df, aes(x = m, y = MSE, color = model_label, group = model_label)) +
  geom_line(linewidth = 0.8) +
  geom_point(size = 2) +
  facet_wrap(~ kernel_sim, scales = "free_y") +
  scale_x_continuous(breaks = m_breaks) +
  labs(x = "m", y = "MSE", color = "Model") +
  theme_bw() +
  theme(
    legend.position = "bottom",
    legend.box.margin = margin(t = -8),
    legend.margin = margin(t = -5),
    legend.spacing.y = unit(0.1, "cm")
  )

p_nll <- ggplot(df, aes(x = m, y = NLL, color = model_label, group = model_label)) +
  geom_line(linewidth = 0.8) +
  geom_point(size = 2) +
  facet_wrap(~ kernel_sim, scales = "free_y") +
  scale_x_continuous(breaks = m_breaks) +
  labs(x = "m", y = "NLL", color = "Model") +
  theme_bw() +
  theme(
    legend.position = "bottom",
    legend.box.margin = margin(t = -8),
    legend.margin = margin(t = -5),
    legend.spacing.y = unit(0.1, "cm")
  )
ggsave(file.path(plot_dir, "MSE_vs_m_by_kernel.pdf"), p_mse, width = 8, height = 5)
ggsave(file.path(plot_dir, "NLL_vs_m_by_kernel.pdf"), p_nll, width = 8, height = 5)

# application table -----------------------------
cleaned_sim_rslt = df_all %>%
  filter(data_type == "data", data_name == "Argo", m == 30) %>%
  distinct(data_name, model, m, .keep_all = TRUE)
comparison_models <- c("MT15", "SM", "DTSM", "NeuVec")
df = cleaned_sim_rslt %>%
  filter(model_label %in% comparison_models) %>%
  select(data_name, model_label, NLL, MSE)
df_table = df %>% pivot_wider(
  id_cols = data_name, 
  names_from = model_label,
  values_from = c(MSE, NLL),
  names_glue = "{model_label}_{.value}"
  )
## find the cell to make bold ----------------
mse_cols <- paste0(comparison_models, "_MSE")
nll_cols <- paste0(comparison_models, "_NLL")
format_bold <- function(x, best) {
  ifelse(
    is.na(x), "",
    ifelse(
      abs(x - best) < 1e-10,
      paste0("\\textbf{", sprintf("%.3f", x), "}"),
      sprintf("%.3f", x)
    )
  )
}
df_table = df_table %>% rowwise() %>%
  mutate(
    best_MSE = min(c_across(all_of(mse_cols)), na.rm = TRUE),
    best_NLL = min(c_across(all_of(nll_cols)), na.rm = TRUE)
  ) %>%
  ungroup()
for (col in mse_cols) {
  df_table[[col]] <- format_bold(df_table[[col]], df_table$best_MSE)
}
for (col in nll_cols) {
  df_table[[col]] <- format_bold(df_table[[col]], df_table$best_NLL)
}
df_table <- df_table %>%
  select(-best_MSE, -best_NLL)
## output table -------------
df_table <- df_table[, c(paste0(comparison_models, "_MSE"), paste0(comparison_models, "_NLL"))]
colnames(df_table) <- c(rep(comparison_models, 2))
latex_table <- df_table %>%
  kable(
    format = "latex",
    booktabs = TRUE,
    digits = 3,
    escape = FALSE,
    caption = "Prediction accuracy for Argo dataset."
  ) %>%
  add_header_above(c("MSE" = 4, "NLL" = 4))
cat(latex_table)



