# Reference values for CB-SEM from lavaan and PLS-SEM from plspm.
.libPaths(c(file.path(Sys.getenv("TEMP"), "rlib_ref"), .libPaths()))
library(lavaan)
library(plspm)
library(jsonlite)

d <- read.csv(file.path("parity", "data", "sem_fixture.csv"))
model <- "skill =~ t1 + t2 + t3
m ~ a*skill + b*x
y ~ c*m + d*skill + e*x
indirect := a*c"
fit <- sem(model, data = d)
pe <- parameterEstimates(fit, standardized = TRUE)
fit_names <- c("chisq", "df", "pvalue", "cfi", "tli", "rmsea",
               "rmsea.ci.lower", "rmsea.ci.upper", "srmr", "logl",
               "aic", "bic", "npar")
fm <- fitMeasures(fit, fit_names)
rob <- parameterEstimates(sem(model, data = d, se = "robust"))
r2 <- lavInspect(fit, "r2")

P <- matrix(0, 4, 4)
nm <- c("x", "skill", "m", "y")
rownames(P) <- colnames(P) <- nm
P["m", "x"] <- 1
P["m", "skill"] <- 1
P["y", "m"] <- 1
P["y", "skill"] <- 1
P["y", "x"] <- 1
blocks <- list(x = "x", skill = c("t1", "t2", "t3"), m = "m", y = "y")
res <- plspm(d, P, blocks, modes = c("A", "A", "A", "A"),
             scheme = "path", scaling = NULL, boot.val = FALSE)

out <- list(
  lavaan = list(
    params = lapply(seq_len(nrow(pe)), function(i) list(
      lhs = pe$lhs[i], op = pe$op[i], rhs = pe$rhs[i],
      est = unname(pe$est[i]), se = unname(pe$se[i]),
      std_all = unname(pe$std.all[i])
    )),
    fit = as.list(fm),
    r2 = as.list(r2),
    robust_params = lapply(seq_len(nrow(rob)), function(i) list(
      lhs = rob$lhs[i], op = rob$op[i], rhs = rob$rhs[i],
      est = unname(rob$est[i]), se = unname(rob$se[i])
    ))
  ),
  plspm = list(
    outer = list(
      weight = setNames(as.list(res$outer_model$weight), res$outer_model$name),
      loading = setNames(as.list(res$outer_model$loading), res$outer_model$name),
      communality = setNames(as.list(res$outer_model$communality), res$outer_model$name),
      redundancy = setNames(as.list(res$outer_model$redundancy), res$outer_model$name)
    ),
    path_coef = as.list(res$path_coef),
    inner_summary = list(
      types = setNames(as.list(res$inner_summary$Type), rownames(res$inner_summary)),
      r_squared = setNames(as.list(res$inner_summary$R2), rownames(res$inner_summary)),
      block_communality = setNames(as.list(res$inner_summary$Block_Communality), rownames(res$inner_summary)),
      mean_redundancy = setNames(as.list(res$inner_summary$Mean_Redundancy), rownames(res$inner_summary)),
      ave = setNames(as.list(res$inner_summary$AVE), rownames(res$inner_summary))
    ),
    unidim = list(
      mode = setNames(as.list(res$unidim$Mode), rownames(res$unidim)),
      mvs = setNames(as.list(res$unidim$MVs), rownames(res$unidim)),
      alpha = setNames(as.list(res$unidim$C.alpha), rownames(res$unidim)),
      dg_rho = setNames(as.list(res$unidim$DG.rho), rownames(res$unidim)),
      eigen = setNames(as.list(res$unidim$eig.1st), rownames(res$unidim)),
      eigen_second = setNames(as.list(res$unidim$eig.2nd), rownames(res$unidim))
    ),
    gof = unname(res$gof)
  )
)
write_json(out, "parity/sem_reference.json", auto_unbox = TRUE,
           digits = 17, pretty = TRUE)
cat("written", nrow(pe), "params\n")