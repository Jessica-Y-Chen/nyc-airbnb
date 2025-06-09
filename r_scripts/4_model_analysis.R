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
  knn = knn_tuned,
  rf = rf_tuned
  # ensemble = ensemble_fit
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

# metrics
get_metrics <- function(tuned_result, runtime_data, model_name) {
  best <- show_best(tuned_result, metric = "accuracy", n = 1)
  
  tibble(
    model = model_name,
    accuracy = best$mean,
    std_err = best$std_err,
    runtime_sec = runtime_data$runtime
  )
}

# results_tbl <- bind_rows(
#   get_metrics(tune_mars_basic, tictoc_mars_basic, "MARS", "Kitchen Sink"),
#   get_metrics(tune_mars_fe, tictoc_mars_fe, "MARS", "Feature Engineered"),
# ) |>
#   arrange(-accuracy)
# 
# save(results_tbl, file = here("results/results_tbl.rda"))



