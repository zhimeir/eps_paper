# Galaxy Zoo figures using the exact palette and theme of the simulation plots.
args <- commandArgs(trailingOnly = TRUE)
log_log <- "--log-log" %in% args
include_bh <- "--include-bh" %in% args
args <- args[!args %in% c("--log-log", "--include-bh")]
if (length(args) != 1 || args[[1]] %in% c("--help", "-h")) {
  cat("Usage: Rscript galaxyzoo/plot_galaxy_zoo_iid.R RESULT_DIRECTORY [--log-log] [--include-bh]\n")
  quit(status = if (length(args) && args[[1]] %in% c("--help", "-h")) 0 else 1)
}
script_arg <- grep("^--file=", commandArgs(), value = TRUE)[[1]]
script <- normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE)
project <- dirname(dirname(script))
source(file.path(project, "plot.R"))
out <- normalizePath(args[[1]], mustWork = TRUE)
config <- fromJSON(file.path(out, "config.json"))
summary <- fromJSON(file.path(out, "results_summary.json"))
palette <- method_palette[c("e-PS", "Greedy", "Uniform")]
fonts <- subset(systemfonts::system_fonts(), family == "Times New Roman" & style == "Regular")
if (!nrow(fonts)) stop("Times New Roman Regular is required")
sysfonts::font_add("reference_serif", regular = fonts$path[[1]])

save_plot <- function(plot, name, width, height) {
  # Leave room for the outer panel's comma-formatted sample-size tick labels.
  plot <- plot + theme(plot.margin = margin(8, 42, 8, 8))
  grDevices::pdf(file.path(out, paste0(name, ".pdf")), width = width, height = height,
                family = "Times", useDingbats = FALSE)
  tryCatch({
    showtext::showtext_begin()
    print(plot + theme_font("reference_serif"))
    showtext::showtext_end()
  }, finally = grDevices::dev.off())
  ragg::agg_png(file.path(out, paste0(name, ".png")), width = width, height = height,
                units = "in", res = 150, background = "white")
  tryCatch(print(plot), finally = grDevices::dev.off())
  message("Wrote ", name, ".pdf/.png")
}

performance <- read.csv(file.path(out, "metrics.csv"))
performance_palette <- palette
if (include_bh) {
  bh <- read.csv(file.path(out, "fixed_horizon_bh", "metrics.csv"))
  bh$actual_votes <- bh$total_votes
  bh$method <- "Fixed-horizon BH"
  fields <- c("method", "actual_votes", "tpr", "tpr_se", "fdr", "fdr_se")
  performance <- rbind(performance[fields], bh[fields])
  performance_palette <- c(palette, "Fixed-horizon BH" = comparison_palette[["Fixed-horizon BH"]])
}
performance$construction <- ifelse(performance$method == "Fixed-horizon BH", "Fixed", "Betting")
performance$setting <- "Galaxy Zoo"
performance$curve <- performance$method
panels <- c("TPR", "FDR")
data <- rbind(
  curve_rows(performance, "TPR", performance$actual_votes, performance$tpr, performance$tpr_se),
  curve_rows(performance, "FDR", performance$actual_votes, performance$fdr, performance$fdr_se))
limits <- c(TPR = 1, FDR = max(1.2 * config$fdr_level, data$upper[data$panel == "FDR"]))
bounds <- expand.grid(setting = "Galaxy Zoo", panel = panels, endpoint = 1:2)
number_labels <- function(x) format(x, big.mark = ",", scientific = FALSE, trim = TRUE)
if (log_log) {
  stopifnot(all(data$x > 0))
  floors <- vapply(panels, function(panel) {
    rows <- data[data$panel == panel, ]
    values <- c(rows$mean, rows$lower, rows$upper, limits[[panel]])
    min(values[values > 0])
  }, numeric(1)) / 5
  # The CSV retains the exact means and bands alongside their display positions.
  data$display_mean <- pmax(data$mean, floors[data$panel])
  data$display_lower <- pmax(data$lower, floors[data$panel])
  data$display_upper <- pmax(data$upper, floors[data$panel])
  plot_data <- transform(data, mean = display_mean, lower = display_lower, upper = display_upper)
  bounds$x <- min(data$x)
  bounds$y <- ifelse(bounds$endpoint == 1, floors[as.character(bounds$panel)], limits[as.character(bounds$panel)])
  breaks <- scales::breaks_log(n = 4)(range(data$x))
  breaks <- c(min(data$x), breaks[breaks > 1.4 * min(data$x) & breaks < max(data$x) / 1.4],
              max(data$x))
  sample_scale <- scale_x_log10(breaks = unique(breaks),
                                labels = scales::label_number(scale_cut = scales::cut_short_scale()))
} else {
  plot_data <- data
  bounds$x <- 0
  bounds$y <- ifelse(bounds$endpoint == 1, 0, limits[as.character(bounds$panel)])
  sample_scale <- scale_x_continuous(breaks = pretty(c(0, summary$total_vote_budget), n = 2),
                                     labels = number_labels)
}
plot <- draw_curves(plot_data, bounds, list(alpha = config$fdr_level), "Galaxy Zoo", panels,
                    "Sample size (simulated votes)", performance_palette) +
  facet_wrap(~panel, nrow = 1, scales = "free_y") + sample_scale
if (log_log) {
  zero_rows <- transform(plot_data[data$mean == 0, ], panel = factor(panel, levels = panels))
  plot <- plot + scale_y_log10(labels = scales::label_log()) +
    geom_point(data = zero_rows, shape = 21, fill = "white", size = 2, show.legend = FALSE) +
    labs(caption = "Open circles mark zero at each panel's display floor.")
}
save_plot(plot, "tpr_fdr_sample_size", 8, 3.6)
write.csv(data, file.path(out, "tpr_fdr_sample_size_plot_data.csv"), row.names = FALSE)

write_json(list(theme_source = normalizePath(file.path(project, "plot.R")),
                font = fonts$path[[1]], palette = as.list(performance_palette),
                uncertainty = "pointwise mean +/- 1.96 replication standard errors",
                replications = config$n_replications, caption_exported = log_log, include_bh = include_bh,
                sample_size_scale = if (log_log) "log10" else "linear",
                performance_scale = if (log_log) "log10" else "linear",
                zero_display_floor = if (log_log) as.list(floors) else NULL,
                panels = panels,
                png_exported = TRUE, pdf_exported = TRUE),
           file.path(out, "plot_metadata.json"), pretty = TRUE, auto_unbox = TRUE, digits = NA)
