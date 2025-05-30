# Final Project ----
# rmse from baseline (null) and linear regression

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)

# handle common conflicts
tidymodels_prefer()

# load trained/fitted results ----
list.files(
  here("results/"),
  pattern = ".rda",
  full.names = TRUE
) |>
  map(
    load,
    envir = .GlobalEnv
  )


# collect models
model_results <- list(
  baseline = baseline_fit,
  null = null_fit,
  en = en_tuned,
  bt = bt_tuned, 
  mars = mars_tuned, 
  nn = nn_tuned, 
  svm_poly = svm_poly_tuned,
  svm_rbf = svm_rbf_tuned,
<<<<<<< HEAD
  knn = knn_tuned
=======
  ensemble = ensemble_fit
>>>>>>> b3ce0d1e49ac2c7e7c994daa0e286e6ebecef3d5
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
  select(model, mean, std_err) %>%
  arrange(mean)

save(models_rmse, file = here("results/models_rmse.rda"))

