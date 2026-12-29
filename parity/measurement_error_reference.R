## Generate external reference values for measurement-error parity checks.
## Run with:
##   Rscript parity/measurement_error_reference.R
## Packages required: mecor, psych, ivreg, mice, sandwich, jsonlite.
## Optional library directories can be supplied through the environment
## variables RLIB_MEASURE and RLIB_REF.

args_full <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args_full, value = TRUE)
if (length(file_arg) > 0) {
  script_path <- sub("^--file=", "", file_arg[1])
  script_dir <- dirname(normalizePath(script_path))
} else {
  script_dir <- getwd()
}
repo_root <- normalizePath(file.path(script_dir, ".."))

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
  library(sandwich)
  library(jsonlite)
})

dat <- read.csv(file.path(script_dir, "data", "measurement_error_fixture.csv"))

val_idx <- which(!is.na(dat$t))
main_idx <- which(is.na(dat$t))

fit_internal <- mecor(
  y ~ MeasError(substitute = w, reference = t) + x1 + x2,
  data = dat, method = "standard", B = 0
)
coef_internal <- fit_internal$corfit$coef
se_internal <- sqrt(diag(fit_internal$corfit$vcov))
uncor_lm <- lm(y ~ w + x1 + x2, data = dat)
uncor_internal <- coef(uncor_lm)
se_uncor_internal <- sqrt(diag(vcov(uncor_lm)))

cal_ext <- lm(t ~ w + x1 + x2, data = dat[val_idx, , drop = FALSE])
fit_external <- mecor(
  y ~ MeasErrorExt(substitute = w, model = cal_ext) + x1 + x2,
  data = dat, method = "standard", B = 0
)
coef_external <- fit_external$corfit$coef
se_external <- sqrt(diag(fit_external$corfit$vcov))

cal_simple <- lm(t ~ w, data = dat[val_idx, , drop = FALSE])
naive_simple <- lm(y ~ w, data = dat)
fit_simple <- mecor(
  y ~ MeasError(substitute = w, reference = t),
  data = dat, method = "standard", B = 0
)
coef_simple <- fit_simple$corfit$coef
se_simple <- sqrt(diag(fit_simple$corfit$vcov))

iv_fit <- ivreg(y ~ w + x1 + x2 | w2 + x1 + x2, data = dat)
iv_coef <- coef(iv_fit)
iv_se_default <- sqrt(diag(vcov(iv_fit)))
iv_se_hc0 <- sqrt(diag(sandwich::vcovHC(iv_fit, type = "HC0")))
iv_se_hc1 <- sqrt(diag(sandwich::vcovHC(iv_fit, type = "HC1")))

rep_mat <- as.matrix(dat[, c("rep1", "rep2", "rep3", "rep4")])
icc <- psych::ICC(rep_mat, lmer = FALSE)
icc_results <- icc$results
icc_out <- list()
for (row_name in rownames(icc_results)) {
  icc_out[[row_name]] <- list(
    ICC = unname(icc_results[row_name, "ICC"]),
    lower = unname(icc_results[row_name, "lower bound"]),
    upper = unname(icc_results[row_name, "upper bound"])
  )
}

Q <- c(1.0, 1.1, 0.95, 1.05, 0.98)
U <- c(0.04, 0.045, 0.038, 0.042, 0.041)
pool_finite <- mice::pool.scalar(Q, U, n = 100, k = 2)
pool_unlimited <- mice::pool.scalar(Q, U)

named_vec <- function(x) {
  out <- as.list(as.numeric(x))
  names(out) <- names(x)
  out
}

ref <- list(
  metadata = list(
    generated_from = "parity/data/measurement_error_fixture.csv",
    n_total = nrow(dat),
    n_validation = length(val_idx),
    mecor_version = as.character(packageVersion("mecor")),
    psych_version = as.character(packageVersion("psych")),
    ivreg_version = as.character(packageVersion("ivreg")),
    mice_version = as.character(packageVersion("mice"))
  ),
  regression_calibration = list(
    internal = list(
      coef = named_vec(coef_internal),
      se = named_vec(se_internal),
      uncorrected_coef = named_vec(uncor_internal),
      uncorrected_se = named_vec(se_uncor_internal)
    ),
    external = list(
      coef = named_vec(coef_external),
      se = named_vec(se_external),
      calibration_coef = named_vec(cal_ext$coefficients)
    ),
    simple = list(
      calibration_coef = named_vec(cal_simple$coefficients),
      calibration_se = named_vec(summary(cal_simple)$coefficients[, "Std. Error"]),
      naive_coef = named_vec(naive_simple$coefficients),
      naive_se = named_vec(summary(naive_simple)$coefficients[, "Std. Error"]),
      corrected_coef = named_vec(coef_simple),
      corrected_se = named_vec(se_simple)
    )
  ),
  measurement_error_iv = list(
    coef = named_vec(iv_coef),
    se_default = named_vec(iv_se_default),
    se_hc0 = named_vec(iv_se_hc0),
    se_hc1 = named_vec(iv_se_hc1)
  ),
  reliability = list(
    icc = icc_out
  ),
  rubin = list(
    finite_df = list(
      qbar = as.numeric(pool_finite$qbar),
      ubar = as.numeric(pool_finite$ubar),
      b = as.numeric(pool_finite$b),
      t = as.numeric(pool_finite$t),
      df = as.numeric(pool_finite$df),
      r = as.numeric(pool_finite$r),
      fmi = as.numeric(pool_finite$fmi)
    ),
    unlimited_df = list(
      qbar = as.numeric(pool_unlimited$qbar),
      ubar = as.numeric(pool_unlimited$ubar),
      b = as.numeric(pool_unlimited$b),
      t = as.numeric(pool_unlimited$t),
      df = as.numeric(pool_unlimited$df),
      r = as.numeric(pool_unlimited$r),
      fmi = as.numeric(pool_unlimited$fmi)
    )
  )
)

out_path <- file.path(script_dir, "measurement_error_reference.json")
writeLines(jsonlite::toJSON(ref, auto_unbox = TRUE, pretty = TRUE, digits = 16), out_path)
cat("Wrote", out_path, "\n")