# E-value method plots, with shared helpers for plot_comparison.R.
parse_plot_args <- function(args, comparison) {
  script <- if (comparison) "plot_comparison.R" else "plot.R"
  if (!length(args) || any(args %in% c("--help", "-h"))) {
    cat(paste0("Usage: Rscript ", script, " DIRECTORY... --labels LABEL... --output DIRECTORY\n"),
      "  --only all|sample-size|stopping|tpr  (default: all)\n",
      "  --log-x      Use log sample size\n",
      "  --no-pdf     Save plot-data CSV files only\n",
      if (comparison) "Compare Oracle e-PS, Adaptive e-PS and fixed-horizon BH.\n" else
        "E-value methods only; each construction is saved as a separate figure.\n", sep = "")
    quit(status = 0)
  }
  opts <- list(directories = character(), labels = character(), output = NULL,
               selection = "all", log_x = FALSE, export_pdf = TRUE, comparison = comparison)
  while (length(args)) {
    option <- args[[1]]
    args <- args[-1]
    if (option == "--log-x") {
      opts$log_x <- TRUE
    } else if (option == "--no-pdf") {
      opts$export_pdf <- FALSE
    } else if (option %in% c("--output", "--only", "--labels")) {
      if (!length(args) || startsWith(args[[1]], "--")) stop("Missing value for ", option)
      count <- if (option == "--labels") match(TRUE, startsWith(args, "--"), nomatch = length(args) + 1L) - 1L else 1L
      field <- switch(option, "--output" = "output", "--only" = "selection", "--labels" = "labels")
      opts[[field]] <- args[seq_len(count)]
      args <- args[-seq_len(count)]
    } else if (startsWith(option, "-")) {
      stop("Unknown option: ", option)
    } else {
      opts$directories <- c(opts$directories, option)
    }
  }
  if (!length(opts$directories) || is.null(opts$output)) stop("Provide input directories and --output")
  if (length(opts$labels) != length(opts$directories) || anyDuplicated(opts$labels)) {
    stop("Provide one unique --labels value per input directory")
  }
  if (!opts$selection %in% c("all", "sample-size", "stopping", "tpr")) stop("Invalid --only value")
  opts$directories <- vapply(opts$directories, normalizePath, character(1), mustWork = TRUE)
  opts
}

# Shared theme from the supplied reference figure's R source.
suppressPackageStartupMessages(library(ggplot2))
suppressPackageStartupMessages(library(jsonlite))

method_palette <- c("e-PS" = "#1c84c6", "Greedy" = "#77AD78", "Uniform" = "#ed5565", "UCB" = "#8064A2")
comparison_palette <- c("Oracle e-PS" = "#1c84c6", "Adaptive e-PS" = "#ed5565", "Fixed-horizon BH" = "#333333")
stopping_panels <- c("Sample size", "stopped FDR")

theme_font <- function(family = "Times New Roman") {
  theme(legend.text = element_text(size = 17, family = family), legend.title = element_blank(),
        axis.title = element_text(size = 17, family = family), axis.text = element_text(size = 14, family = family),
        strip.text = element_text(size = 17, family = family), legend.background = element_blank(),
        plot.title = element_text(size = 17, family = family, hjust = .5),
        plot.caption = element_text(size = 14, family = family, hjust = 0))
}

curve_rows <- function(data, panel, x, mean, se, cap = 1) {
  cbind(data[c("construction", "method", "setting", "curve")],
        data.frame(panel = panel, x = x, mean = mean, se = se,
                   lower = pmax(0, mean - 1.96 * se), upper = pmin(cap, mean + 1.96 * se)))
}

draw_curves <- function(data, bounds, config, settings, panels, xlabel, palette) {
  curves <- names(palette)[names(palette) %in% data$curve]
  data$curve <- factor(data$curve, levels = curves)
  data$setting <- factor(data$setting, levels = settings)
  bounds$setting <- factor(bounds$setting, levels = settings)
  data$panel <- factor(data$panel, levels = panels)
  bounds$panel <- factor(bounds$panel, levels = panels)
  p <- ggplot(data, aes(x = x, y = mean, colour = curve, fill = curve, group = curve)) +
    geom_ribbon(aes(ymin = lower, ymax = upper), alpha = .12, colour = NA, show.legend = FALSE) +
    geom_line(linewidth = 0.5) + geom_point(size = 2) +
    geom_blank(data = bounds, aes(x = x, y = y), inherit.aes = FALSE) +
    facet_grid(panel ~ setting, scales = "free_y") +
    scale_colour_manual(values = palette, breaks = curves) +
    scale_fill_manual(values = palette, breaks = curves) +
    labs(x = xlabel, y = NULL) +
    theme_bw() + theme_font() + theme(legend.position = "top", panel.spacing = grid::unit(2, "lines"))
  fdr_panels <- panels[panels %in% c("FDR", "FDP", "stopped FDR")]
  if (length(fdr_panels)) {
    reference <- data.frame(panel = factor(fdr_panels, levels = panels), alpha = config$alpha)
    p <- p + geom_hline(data = reference, aes(yintercept = alpha), colour = "#333333",
                        linetype = "dashed", linewidth = .5)
  }
  p
}

save_figures <- function(name, data, bounds, config, settings, panels, xlabel, opts, palette, width, height, xscale = NULL) {
  figures <- if (opts$comparison) "comparison" else config$constructions
  groups <- if (opts$comparison) "all" else c("main", if (all(c("e-PS", "UCB") %in% config$methods)) "ucb_comparison")
  for (construction in figures) {
    for (group in groups) {
    selected <- if (opts$comparison) data else data[data$construction == construction, ]
    if (!opts$comparison) {
      methods <- if (group == "ucb_comparison") c("e-PS", "UCB") else setdiff(config$methods, "UCB")
      selected <- selected[selected$method %in% methods, ]
    }
    stopifnot(nrow(selected) > 0)
    plot <- draw_curves(selected, bounds, config, settings, panels, xlabel, palette)
    if (!is.null(xscale)) plot <- plot + xscale
    filename <- paste(tolower(construction), name, sep = "_")
    if (group == "ucb_comparison") filename <- paste0(filename, "_ucb_comparison")
    if (opts$export_pdf) {
      grDevices::pdf(file.path(opts$output, paste0(filename, ".pdf")), width = width, height = height,
                     family = "Times", useDingbats = FALSE)
      tryCatch({
        showtext::showtext_begin()
        print(plot + theme_font("reference_serif"))
        showtext::showtext_end()
      }, finally = grDevices::dev.off())
    }
    write.csv(selected, file.path(opts$output, paste0(filename, "_plot_data.csv")), row.names = FALSE)
    message("Wrote ", filename)
    }
  }
}


plot_betting_row <- function(read_summaries, config, settings, opts) {
  palette <- method_palette[c("e-PS", "Greedy", "Uniform")]
  budget <- read_summaries("summary.csv")
  stop <- read_summaries("stopping_summary.csv")
  budget <- budget[budget$method %in% names(palette), ]
  stop <- stop[stop$method %in% names(palette), ]
  last <- min(config$K, max(c(1, stop$discoveries[stop$reached_trials > 0])) + 1)
  stop <- stop[stop$discoveries <= last, ]
  x <- if (opts$log_x) log(budget$budget) else budget$budget
  rows <- list(curve_rows(budget, "Power", x, budget$tpr, budget$tpr_se),
               curve_rows(budget, "FDP", x, budget$fdr, budget$fdr_se),
               curve_rows(stop, "Sample size", stop$discoveries, stop$mean_capped_pulls,
                          stop$capped_pulls_se, config$horizon),
               curve_rows(stop, "stopped FDR", stop$discoveries, stop$fdr_at_capped_stop,
                          stop$fdr_at_capped_stop_se))
  plots <- lapply(seq_along(rows), function(i) {
    data <- rows[[i]]
    panel <- unique(data$panel)
    ymax <- if (i == 3) config$horizon else if (i == 1) 1 else max(1.2 * config$alpha, data$upper)
    bounds <- data.frame(setting = settings, panel = panel,
                         x = if (i <= 2) min(x) else 1, y = 0)
    bounds <- rbind(bounds, transform(bounds, y = ymax))
    xlabel <- if (i <= 2) {
      if (opts$log_x) expression(log(T)) else "Sample size"
    } else expression(paste("Rejection target, ", r))
    draw_curves(data, bounds, config, settings, panel, xlabel, palette) +
      facet_wrap(~panel, nrow = 1, scales = "free") +
      theme(plot.margin = margin(5.5, 20, 5.5, 8)) +
      scale_x_continuous(breaks = pretty(range(data$x), n = 3),
                         labels = function(x) format(x, big.mark = ",", scientific = FALSE, trim = TRUE))
  })
  filename <- "betting_four_panels"
  if (opts$export_pdf) {
    grDevices::pdf(file.path(opts$output, paste0(filename, ".pdf")), width = 16, height = 4,
                   family = "Times", useDingbats = FALSE)
    tryCatch({
      grid::grid.newpage()
      showtext::showtext_begin()
      plots <- lapply(plots, function(p) p + theme_font("reference_serif"))
      grob <- ggplotGrob(plots[[1]])
      legend <- grob$grobs[[which(grob$layout$name == "guide-box-top")]]
      grid::pushViewport(grid::viewport(layout = grid::grid.layout(2, 4,
                         heights = grid::unit(c(.55, 3.45), "in"))))
      grid::pushViewport(grid::viewport(layout.pos.row = 1, layout.pos.col = 1:4))
      grid::grid.draw(legend)
      grid::popViewport()
      for (i in seq_along(plots)) {
        print(plots[[i]] + theme(legend.position = "none"), newpage = FALSE,
              vp = grid::viewport(layout.pos.row = 2, layout.pos.col = i))
      }
      grid::popViewport()
      showtext::showtext_end()
    }, finally = grDevices::dev.off())
  }
  data <- do.call(rbind, lapply(seq_along(rows), function(i) transform(rows[[i]], subfigure = i)))
  write.csv(data, file.path(opts$output, paste0(filename, "_plot_data.csv")), row.names = FALSE)
  message("Wrote ", filename)
}

plot_results <- function(args = commandArgs(trailingOnly = TRUE), comparison = FALSE) {
  opts <- parse_plot_args(args, comparison)
  settings <- opts$labels
  fonts <- subset(systemfonts::system_fonts(), family == "Times New Roman" & style == "Regular")
  if (!nrow(fonts)) stop("Times New Roman Regular is required; no substitute font is selected")
  if (opts$export_pdf) sysfonts::font_add("reference_serif", regular = fonts$path[[1]])
  dir.create(opts$output, recursive = TRUE, showWarnings = FALSE)
  configs <- lapply(opts$directories, function(path) fromJSON(file.path(path, "config.json")))
  config <- configs[[1]]
  palette <- if (comparison) comparison_palette else method_palette[config$methods]
  for (current in configs) {
    for (field in c("K", "trials", "horizon", "alpha", "budgets", "theta", "specified_alternative")) {
      if (!isTRUE(all.equal(config[[field]], current[[field]]))) stop("Incompatible ", field)
    }
    if (comparison) {
      if (!all(c("Oracle", "Adaptive") %in% current$constructions) || !"e-PS" %in% current$methods) {
        stop("The comparison requires both Oracle and Adaptive e-PS results in every input")
      }
    } else {
      stopifnot(setequal(config$methods, current$methods), setequal(config$constructions, current$constructions))
    }
  }
  read_summaries <- function(filename) {
    do.call(rbind, lapply(seq_along(settings), function(i) {
      data <- read.csv(file.path(opts$directories[[i]], filename))
      if (comparison) {
        data <- data[(data$method == "e-PS" & data$construction %in% c("Oracle", "Adaptive")) |
                     (data$method == "BH" & data$construction == "Fixed"), ]
        data$curve <- ifelse(data$method == "BH", "Fixed-horizon BH", paste(data$construction, "e-PS"))
        if (!setequal(unique(data$curve), names(palette))) {
          stop("Missing Oracle e-PS, Adaptive e-PS or BH results in ", opts$directories[[i]], "/", filename)
        }
      } else {
        data <- data[data$construction %in% config$constructions & data$method %in% config$methods, ]
        data$curve <- data$method
      }
      data$setting <- settings[[i]]
      data
    }))
  }
  betting_row <- !comparison && opts$selection == "all" && length(settings) == 1 &&
    identical(config$family, "gaussian") && config$dimension == 1 &&
    identical(config$constructions, "Betting")
  if (betting_row) {
    plot_betting_row(read_summaries, config, settings, opts)
    write_json(list(inputs = opts$directories, layout = "four panels in one row",
                    curves = c("e-PS", "Greedy", "Uniform"), png_exported = FALSE,
                    pdf_exported = opts$export_pdf), file.path(opts$output, "plot_metadata.json"),
               pretty = TRUE, auto_unbox = TRUE)
    return(invisible(NULL))
  }
  width <- max(6, 3 * length(settings))
  if (opts$selection %in% c("all", "sample-size", "tpr")) {
    summary <- read_summaries("summary.csv")
    x <- if (opts$log_x) log(summary$budget) else summary$budget
    data <- curve_rows(summary, "TPR", x, summary$tpr, summary$tpr_se)
    panels <- "TPR"
    if (opts$selection != "tpr") {
      data <- rbind(data, curve_rows(summary, "FDR", x, summary$fdr, summary$fdr_se))
      panels <- c("TPR", "FDR")
    }
    limits <- c(TPR = 1, FDR = max(1.2 * config$alpha, summary$fdr + 1.96 * summary$fdr_se))
    bounds <- expand.grid(setting = settings, panel = panels, endpoint = 1:2)
    bounds$x <- if (opts$log_x) min(x) else 0
    bounds$y <- ifelse(bounds$endpoint == 1, 0, limits[as.character(bounds$panel)])
    xlabel <- if (opts$log_x) expression(log(T)) else "Sample size (total arm pulls)"
    xscale <- if (opts$log_x) NULL else scale_x_continuous(breaks = pretty(c(0, config$horizon), n = 3),
                             labels = function(x) format(x, big.mark = ",", scientific = FALSE, trim = TRUE))
    save_figures(if (opts$selection == "tpr") "tpr" else "tpr_fdr_sample_size",
                 data, bounds, config, settings, panels, xlabel, opts, palette, width, 5.8, xscale)
  }
  if (opts$selection %in% c("all", "stopping")) {
    summary <- read_summaries("stopping_summary.csv")
    last <- min(config$K, max(c(1, summary$discoveries[summary$reached_trials > 0])) + 1)
    summary <- summary[summary$discoveries <= last, ]
    data <- rbind(curve_rows(summary, stopping_panels[1], summary$discoveries, summary$mean_capped_pulls,
                             summary$capped_pulls_se, config$horizon),
                  curve_rows(summary, stopping_panels[2], summary$discoveries, summary$fdr_at_capped_stop,
                             summary$fdr_at_capped_stop_se))
    fdr_max <- max(1.2 * config$alpha, data$upper[data$panel == stopping_panels[2]])
    bounds <- do.call(rbind, lapply(settings, function(setting) data.frame(
      setting = setting, panel = rep(stopping_panels, each = 2), x = rep(c(1, last), 2),
      y = c(0, config$horizon, 0, fdr_max))))
    xscale <- scale_x_continuous(breaks = pretty(c(1, last), n = 4))
    is_fdr <- data$panel == stopping_panels[2]
    bounds_is_fdr <- bounds$panel == stopping_panels[2]
    save_figures("stopping_times", data[!is_fdr, ], bounds[!bounds_is_fdr, ],
                 config, settings, stopping_panels[1],
                 expression(paste("Rejection target, ", r)), opts, palette, width, 3.4, xscale)
    save_figures("stopping_fdr", data[is_fdr, ], bounds[bounds_is_fdr, ],
                 config, settings, stopping_panels[2],
                 expression(paste("Rejection target, ", r)), opts, palette, width, 3.4, xscale)
  }
  write_json(list(R_version = R.version.string, ggplot2_version = as.character(packageVersion("ggplot2")),
                  font = fonts$path[[1]], inputs = opts$directories, labels = settings, selection = opts$selection,
                  constructions = config$constructions, separate_constructions = !comparison,
                  comparison = comparison, separate_ucb_comparison = !comparison && all(c("e-PS", "UCB") %in% config$methods),
                  png_exported = FALSE, curves = names(palette),
                  log_x = opts$log_x, pdf_exported = opts$export_pdf, palette = as.list(palette)),
             file.path(opts$output, "plot_metadata.json"), pretty = TRUE, auto_unbox = TRUE)
}

if (sys.nframe() == 0L) plot_results()
