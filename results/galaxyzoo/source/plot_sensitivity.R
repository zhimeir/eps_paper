# e-PS TPR under the three score-variance coefficients.
script <- normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[[1]]))
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript plot_sensitivity.R ANALYSIS_DIRECTORY")
source(file.path(dirname(script), "plot.R"))
out <- normalizePath(args[[1]], mustWork = TRUE)
config <- fromJSON(file.path(out, "analysis_metadata.json"))
budget <- read.csv(file.path(out, "budget_summary.csv"))
budget <- budget[budget$method == "e-PS", ]
settings <- config$settings
palette <- setNames(method_palette[c("Greedy", "e-PS", "UCB")], paste("a =", config$scales))
fonts <- subset(systemfonts::system_fonts(), family == "Times New Roman" & style == "Regular")
if (!nrow(fonts)) stop("Times New Roman Regular is required")
sysfonts::font_add("reference_serif", regular = fonts$path[[1]])

budget$curve <- paste("a =", budget$a)
curves <- curve_rows(budget, "TPR", budget$budget / 1000, budget$tpr, budget$tpr_se)
bounds <- expand.grid(setting = settings, panel = "TPR", x = 0, y = c(0, 1))
limits <- c(0, config$horizon / 1000)
for (construction in c("Oracle", "Adaptive")) {
  rows <- curves[curves$construction == construction, ]
  if (any(table(factor(rows$setting, settings), factor(rows$curve, names(palette))) == 0)) {
    stop("Missing e-PS TPR curves for ", construction)
  }
  graph <- draw_curves(rows, bounds, config, settings, "TPR",
                       "Sample size (thousands of arm pulls)", palette) +
    facet_grid(. ~ setting) + labs(y = "TPR") +
    theme(legend.position = "top", panel.spacing.x = grid::unit(.6, "lines"),
          plot.margin = margin(5.5, 14, 5.5, 6)) +
    theme_font("reference_serif") +
    scale_x_continuous(breaks = pretty(limits, n = 4), limits = limits)
  filename <- paste0(tolower(construction), "_eps_tpr.pdf")
  grDevices::pdf(file.path(out, filename), width = 12, height = 3.5,
                 family = "Times", useDingbats = FALSE)
  tryCatch({
    showtext::showtext_begin()
    print(graph)
    showtext::showtext_end()
  }, finally = grDevices::dev.off())
  message("Wrote ", filename)
}
