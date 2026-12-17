# Manuscript Figure 1 follows the single-row simulation plots in plot.R.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript plot_intro.R FIGURE_DIRECTORY")
out <- normalizePath(args[[1]], mustWork = TRUE)
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[[1]])
source(file.path(dirname(normalizePath(script)), "plot.R"))
library(grid)

targets <- read.csv(file.path(out, "target_budgets.csv"))
rates <- read.csv(file.path(out, "fdr_by_budget.csv"))
alpha <- unique(rates$alpha)
stopifnot(length(alpha) == 1L, all(targets$tpr_before < targets$target_tpr_pct / 100),
          all(targets$tpr_at_budget >= targets$target_tpr_pct / 100))
fonts <- subset(systemfonts::system_fonts(), family == "Times New Roman" & style == "Regular")
if (!nrow(fonts)) stop("Times New Roman Regular is required")
sysfonts::font_add("reference_serif", regular = fonts$path[[1]])

palette <- method_palette[c("e-PS", "Uniform")]
panel <- function(data, mapping, title, xlabel) {
  data$panel <- title
  ggplot(data, mapping) +
    geom_line(linewidth = .5) + geom_point(size = 2) +
    facet_wrap(~panel, nrow = 1) +
    scale_colour_manual(values = palette, breaks = names(palette)) +
    labs(x = xlabel, y = NULL) +
    theme_bw() + theme_font("reference_serif") +
    theme(legend.position = "top", plot.margin = margin(5.5, 20, 5.5, 8))
}

left <- panel(targets, aes(target_tpr_pct, budget, colour = method),
              "Sampling budget", "Target TPR (%)") +
  scale_x_continuous(breaks = unique(targets$target_tpr_pct)) +
  scale_y_log10(breaks = c(100, 1000, 10000), labels = expression(10^2, 10^3, 10^4))
right <- panel(rates, aes(log_budget, fdr, colour = method), "FDR", expression(log(T))) +
  geom_hline(yintercept = alpha, colour = "#333333", linetype = "dashed", linewidth = .5) +
  scale_x_continuous(breaks = 4:10) +
  expand_limits(y = c(0, 1.2 * alpha))

draw <- function() {
  grid.newpage()
  guides <- ggplotGrob(left)
  legend <- guides$grobs[[which(guides$layout$name == "guide-box-top")]]
  plots <- lapply(list(left, right), function(p) ggplotGrob(p + theme(legend.position = "none")))
  plots[[1]]$widths <- plots[[2]]$widths <- unit.pmax(plots[[1]]$widths, plots[[2]]$widths)
  plots[[1]]$heights <- plots[[2]]$heights <- unit.pmax(plots[[1]]$heights, plots[[2]]$heights)
  pushViewport(viewport(layout = grid.layout(2, 2, heights = unit(c(.55, 1), c("in", "null")))))
  pushViewport(viewport(layout.pos.row = 1, layout.pos.col = 1:2))
  grid.draw(legend)
  popViewport()
  for (i in 1:2) {
    pushViewport(viewport(layout.pos.row = 2, layout.pos.col = i))
    grid.draw(plots[[i]])
    popViewport()
  }
  popViewport()
}

for (format in c("pdf", "png")) {
  path <- file.path(out, paste0("figure1.", format))
  if (format == "pdf") {
    pdf(path, width = 10, height = 4, family = "Times", useDingbats = FALSE,
        title = "Figure 1. Multivariate Gaussian mean-shift testing")
    showtext::showtext_opts(dpi = 72)
  } else {
    ragg::agg_png(path, width = 10, height = 4, units = "in", res = 240)
    showtext::showtext_opts(dpi = 240)
  }
  tryCatch({
    showtext::showtext_begin()
    draw()
    showtext::showtext_end()
  }, finally = dev.off())
  message("Wrote ", path)
}
