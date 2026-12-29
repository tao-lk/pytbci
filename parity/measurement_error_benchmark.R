## Measure per-call wall-clock time for R reference implementations.
## Run with:
##   Rscript parity/measurement_error_benchmark.R

args_full <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args_full, value = TRUE)
if (length(file_arg) > 0) {
  script_path <- sub("^--file=", "", file_arg[1])
  script_dir <- dirname(normalizePath(script_path))
} else {
  script_dir <- getwd()
}

extra_libs <- c(Sys.getenv("RLIB_MEASURE"), Sys.getenv("RLIB_REF"))
extra_libs <- extra_libs[nzchar(extra_libs)]
if (length(extra_libs) > 0) {
  .libPaths(c(extra_libs, .libPaths()))
}

suppressPackageStartupMessages({
  library(mecor)
  library(psych)
  library(ivreg)
  library(mice)
  library(jsonlite)
})

dat <- read.csv(file.path(script_dir, "data", "measurement_error_fixture.csv"))
val_idx <- which(!is.na(dat$t))
rep_mat <- as.matrix(dat[, c("rep1", "rep2", "rep3", "rep4")])
Q <- c(1.0, 1.1, 0.95, 1.05, 0.98)
U <- c(0.04, 0.045, 0.038, 0.042, 0.041)

time_median_ms <- function(expr, times = 30) {
  expr_call <- substitute(expr)
  env <- parent.frame()
  mb <- microbenchmark::microbenchmark(eval(expr_call, envir = env), times = times)
  median(mb$time) / 1e6
}

cal_ext <- lm(t ~ w + x1 + x2, data = dat[val_idx, , drop = FALSE])

timings <- list(
  reliability_psych_icc_ms = time_median_ms(
    psych::ICC(rep_mat, lmer = FALSE), 30
  ),
  regression_calibration_internal_mecor_ms = time_median_ms(
    mecor(y ~ MeasError(substitute = w, reference = t) + x1 + x2,
          data = dat, method = "standard", B = 0), 30
  ),
  regression_calibration_external_mecor_ms = time_median_ms(
    mecor(y ~ MeasErrorExt(substitute = w, model = cal_ext) + x1 + x2,
          data = dat, method = "standard", B = 0), 30
  ),
  attenuation_simple_mecor_ms = time_median_ms(
    mecor(y ~ MeasError(substitute = w, reference = t),
          data = dat, method = "standard", B = 0), 30
  ),
  measurement_error_iv_ivreg_ms = time_median_ms(
    ivreg::ivreg(y ~ w + x1 + x2 | w2 + x1 + x2, data = dat), 30
  ),
  pool_rubin_mice_ms = time_median_ms(
    mice::pool.scalar(Q, U, n = 100, k = 2), 500
  )
)

out_path <- file.path(script_dir, "measurement_error_r_timings.json")
writeLines(jsonlite::toJSON(timings, auto_unbox = TRUE, pretty = TRUE, digits = 10), out_path)
cat("Wrote", out_path, "\n")