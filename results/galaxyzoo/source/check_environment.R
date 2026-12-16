# Check the plotting environment before starting a full experiment.
versions <- c(ggplot2 = "4.0.3", jsonlite = "2.0.0", ragg = "1.5.2",
              showtext = "0.9.8", sysfonts = "0.8.9", systemfonts = "1.3.2")
for (package in names(versions)) {
  if (!requireNamespace(package, quietly = TRUE)) stop("Install R package: ", package)
  actual <- as.character(packageVersion(package))
  if (actual != versions[[package]]) stop(package, " must be version ", versions[[package]], "; found ", actual)
}
fonts <- subset(systemfonts::system_fonts(), family == "Times New Roman" & style == "Regular")
if (!nrow(fonts)) stop("Install Times New Roman Regular")
message("Plotting dependencies and font verified")
