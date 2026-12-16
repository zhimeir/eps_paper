# Jester results using the exact palette and theme of the simulation plots.
script_arg <- grep("^--file=", commandArgs(), value = TRUE)[[1]]
script <- normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE)
project <- dirname(dirname(script))
args <- commandArgs(trailingOnly = TRUE)
if (length(args) > 1 || any(args %in% c("--help", "-h"))) {
  cat("Usage: Rscript joke/plot_jester.R [RESULT_DIRECTORY]\n")
  quit(status = if (any(args %in% c("--help", "-h"))) 0 else 1)
}
out <- normalizePath(if (length(args)) args[[1]] else
                       file.path(dirname(script), "results", "loglog_s2_a01"), mustWork = TRUE)
theme_source <- file.path(project, "plot.R")
source(theme_source)
config <- fromJSON(file.path(out, "config.json"))
summary <- read.csv(file.path(out, "summary.csv"))
palette <- method_palette[c("e-PS", "Greedy", "Uniform")]
required <- c("construction", "method", "budget", "tpr", "tpr_se", "fdr", "fdr_se")
if (!all(required %in% names(summary)) || !setequal(unique(summary$method), names(palette))) {
  stop("Expected e-PS, Greedy and Uniform budget summaries")
}
if (!all(is.finite(as.matrix(summary[c("budget", "tpr", "tpr_se", "fdr", "fdr_se")])))) {
  stop("Summary values must be finite")
}
stopifnot(all(summary$budget > 0), all(summary$tpr_se >= 0), all(summary$fdr_se >= 0),
          config$alpha > 0, config$alpha < 1)
for (method in names(palette)) {
  if (!identical(as.numeric(summary$budget[summary$method == method]), as.numeric(config$budgets))) {
    stop("Checkpoint budgets do not match config.json for ", method)
  }
}
fonts <- subset(systemfonts::system_fonts(), family == "Times New Roman" & style == "Regular")
if (!nrow(fonts)) stop("Times New Roman Regular is required; no substitute font is selected")
sysfonts::font_add("reference_serif", regular = fonts$path[[1]])

summary$setting <- "Jester"
summary$curve <- summary$method
panels <- c("TPR", "FDR")
x <- log(summary$budget)
data <- rbind(curve_rows(summary, panels[[1]], x, summary$tpr, summary$tpr_se),
              curve_rows(summary, panels[[2]], x, summary$fdr, summary$fdr_se))
limits <- c(TPR = 1, FDR = max(1.2 * config$alpha, data$upper[data$panel == "FDR"]))
bounds <- expand.grid(setting = "Jester", panel = panels, endpoint = 1:2)
bounds$x <- min(x)
bounds$y <- ifelse(bounds$endpoint == 1, 0, limits[as.character(bounds$panel)])
plot <- draw_curves(data, bounds, config, "Jester", panels, expression(log(T)), palette) +
  facet_wrap(~panel, nrow = 1, scales = "free_y")

# Use the same Times font registration and PDF device as plot.R.
grDevices::pdf(file.path(out, "jester.pdf"), width = 8, height = 4,
              family = "Times", useDingbats = FALSE)
tryCatch({
  showtext::showtext_begin()
  print(plot + theme_font("reference_serif"))
  showtext::showtext_end()
}, finally = grDevices::dev.off())

# Keep the companion PNG preview in the same font and layout.
ragg::agg_png(file.path(out, "jester.png"), width = 8, height = 4,
              units = "in", res = 180, background = "white")
tryCatch(print(plot), finally = grDevices::dev.off())
write.csv(data, file.path(out, "jester_plot_data.csv"), row.names = FALSE)
write_json(list(generator = script, theme_source = normalizePath(theme_source),
                R_version = R.version.string, ggplot2_version = as.character(packageVersion("ggplot2")),
                font = fonts$path[[1]], palette = as.list(palette),
                layout = "TPR and FDR in one row", log_x = TRUE,
                uncertainty = "pointwise mean +/- 1.96 replication standard errors",
                replications = config$trials, pdf_exported = TRUE, png_exported = TRUE),
           file.path(out, "plot_metadata.json"), pretty = TRUE, auto_unbox = TRUE)
message("Wrote jester.pdf/.png using the simulation theme")
