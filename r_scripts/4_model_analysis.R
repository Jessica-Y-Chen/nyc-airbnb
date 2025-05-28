# Final Project ----
# rmse from baseline (null) and linear regression

# load packages ----
library(dplyr)
library(purrr)

# collect models
model_results <- list(
  null = null_fit,
  lm = lm_fit,
  en = en_tuned
)

# models rmse's mean and std err
models_rmse <- map_dfr(model_results, function(mod) {
  if (inherits(mod, "tune_results")) {
    show_best(mod, metric = "rmse", n = 1)
  } else {
    collect_metrics(mod) %>%
      filter(.metric == "rmse")
  }
}, .id = "model") %>%
  select(model, mean, std_err)

save(models_rmse, file = here("results/models_rmse.rda"))
