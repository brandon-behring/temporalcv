#!/usr/bin/env Rscript
# Run conformalForecast::acp, adaptive conformal prediction, on the errors in aci_data.csv
# and write what R returns.
#
# Usage: Rscript generate_aci_reference.R <directory>     (make_aci_reference.py calls it)
#
# Input, written by make_aci_reference.py:
#   aci_data.csv     case, i, error. The errors are C99 hexadecimal floats, so that R reads
#                    the same bits that Python wrote.
#   aci_runs.csv     run, case, alpha, gamma, rolling, ncal: one call of acp each, with
#                    symmetric = TRUE (absolute errors) and the forecasts all zero, so that
#                    each interval is (-q, q) exactly.
# Output, committed as R wrote it:
#   aci_reference.csv  run, i, alpha_t, upper: for every period i after the first ncal,
#                      the level alpha_t and the upper bound q of the interval acp gave it,
#                      in hexadecimal.
#   aci_r_session.txt  the versions of R, conformalForecast and ggdist.
#   aci_echo.csv       the data as R read them, in hexadecimal, and
#   aci_runs_echo.csv  the runs likewise. make_aci_reference.py compares both with what it
#                      wrote; they are not committed.
#
# Any warning stops the script (options(warn = 2)).
suppressPackageStartupMessages(library(conformalForecast))
options(warn = 2)

args <- commandArgs(trailingOnly = TRUE)
dir <- if (length(args) > 0) args[1] else "."
data <- read.csv(file.path(dir, "aci_data.csv"), stringsAsFactors = FALSE,
                 colClasses = c("character", "integer", "character"))
data$value <- as.numeric(data$error)
runs <- read.csv(file.path(dir, "aci_runs.csv"), stringsAsFactors = FALSE,
                 colClasses = c("character", "character", "character", "character",
                                "logical", "integer"))

rows <- list()
for (r in seq_len(nrow(runs))) {
  run <- runs[r, ]
  errors <- data$value[data$case == run$case]
  n <- length(errors)
  stopifnot(n > run$ncal, identical(data$i[data$case == run$case], seq_len(n)))
  object <- structure(
    list(x = ts(errors), series = run$case,
         MEAN = ts(matrix(0, nrow = n, ncol = 1)),
         ERROR = ts(matrix(errors, ncol = 1)),
         level = 100 * (1 - as.numeric(run$alpha)), forward = FALSE),
    class = c("cvforecast", "forecast")
  )
  result <- acp(object, alpha = as.numeric(run$alpha), gamma = as.numeric(run$gamma),
                symmetric = TRUE, ncal = run$ncal, rolling = run$rolling)
  periods <- seq(run$ncal + 1L, n)
  rows[[r]] <- data.frame(
    run = run$run, i = periods,
    alpha_t = sprintf("%a", result$model$alpha_update$alpha[[1]][periods, 1]),
    upper = sprintf("%a", result$UPPER[[1]][periods, 1])
  )
}
write.csv(do.call(rbind, rows), file.path(dir, "aci_reference.csv"), row.names = FALSE,
          quote = FALSE)
write.csv(data.frame(case = data$case, i = data$i, error = sprintf("%a", data$value)),
          file.path(dir, "aci_echo.csv"), row.names = FALSE, quote = FALSE)
write.csv(data.frame(run = runs$run, case = runs$case,
                     alpha = sprintf("%a", as.numeric(runs$alpha)),
                     gamma = sprintf("%a", as.numeric(runs$gamma)),
                     rolling = ifelse(runs$rolling, "TRUE", "FALSE"), ncal = runs$ncal),
          file.path(dir, "aci_runs_echo.csv"), row.names = FALSE, quote = FALSE)
writeLines(c(R.version.string,
             paste("conformalForecast", as.character(packageVersion("conformalForecast"))),
             paste("ggdist", as.character(packageVersion("ggdist")))),
           file.path(dir, "aci_r_session.txt"))
cat("runs written:", length(rows), "\n")
