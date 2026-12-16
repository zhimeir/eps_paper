# Use the same R theme and uncertainty bands as the other applications.
script_arg <- grep("^--file=", commandArgs(), value = TRUE)[[1]]
script <- normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE)
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L || args[[1]] %in% c("--help", "-h")) {
  cat("Usage: Rscript watermark/plot_watermark.R RESULT_DIRECTORY\n")
  quit(status = if (length(args) == 1L && args[[1]] %in% c("--help", "-h")) 0 else 1)
}
source(file.path(dirname(dirname(script)), "plot.R"))
out <- normalizePath(args[[1]], mustWork = TRUE)
config <- fromJSON(file.path(out, "config.json"))
summary <- read.csv(file.path(out, "summary.csv"))
palette <- method_palette[config$methods]
for (method in config$methods) {
  stopifnot(identical(as.numeric(summary$budget[summary$method == method]),
                      as.numeric(config$budgets)))
}

summary$construction <- "Betting"
summary$setting <- "Watermark detection"
summary$curve <- summary$method
panels <- c("TPR", "FDR")
data <- rbind(curve_rows(summary, "TPR", summary$budget, summary$tpr, summary$tpr_se),
              curve_rows(summary, "FDR", summary$budget, summary$fdr, summary$fdr_se))
bounds <- expand.grid(setting = "Watermark detection", panel = panels, endpoint = 1:2)
limits <- c(TPR = 1, FDR = max(1.2 * config$alpha, data$upper[data$panel == "FDR"]))
bounds$x <- min(summary$budget)
bounds$y <- ifelse(bounds$endpoint == 1, 0, limits[as.character(bounds$panel)])
trial_count <- config$trials
stopifnot(trial_count == config$repetitions_per_pool * length(config$pool_ids))
title <- if (isTRUE(config$paper_pool_sizes)) "Watermark detection" else "Watermark detection pilot"
plot <- draw_curves(data, bounds, config, "Watermark detection", panels,
                    "Evaluation token reads", palette) +
  facet_wrap(~panel, nrow = 1, scales = "free_y") +
  scale_x_continuous(labels = scales::label_comma()) +
  labs(title = title,
       subtitle = sprintf("%d repetitions across %d pools, %d streams per repetition",
                          trial_count, length(config$pool_ids), config$K)) +
  theme(plot.subtitle = element_text(hjust = .5, size = 12),
        plot.margin = margin(8, 14, 8, 10))

fonts <- subset(systemfonts::system_fonts(), family == "Times New Roman" & style == "Regular")
if (!nrow(fonts)) stop("Times New Roman Regular is required")
sysfonts::font_add("reference_serif", regular = fonts$path[[1]])
plot <- plot + theme_font("reference_serif") +
  theme(plot.subtitle = element_text(family = "reference_serif", hjust = .5, size = 12))
grDevices::pdf(file.path(out, "watermark.pdf"), width = 9, height = 4.4,
              family = "Times", useDingbats = FALSE)
tryCatch({
  showtext::showtext_begin()
  print(plot)
  showtext::showtext_end()
}, finally = grDevices::dev.off())
write.csv(data, file.path(out, "watermark_plot_data.csv"), row.names = FALSE)
message("Wrote watermark.pdf using the simulation theme")
