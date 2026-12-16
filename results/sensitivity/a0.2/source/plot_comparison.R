# Compare Oracle e-PS, Adaptive e-PS and fixed-horizon BH using the shared theme.
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
source(file.path(dirname(normalizePath(script, mustWork = TRUE)), "plot.R"))
plot_results(comparison = TRUE)
