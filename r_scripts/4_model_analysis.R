# Final Project ----
# rmse from baseline (null) and linear regression

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)
library(purrr)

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

load(here("data/airbnb_train.rda"))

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
)

model_runtimes <- list(
  baseline = tictoc_baseline,
  null = tictoc_null,
  en = tictoc_en_simple,
  bt = tictoc_bt_tuned,
  mars = tictoc_mars_simple,
  nn = tictoc_nn_tuned,
  svm_poly = tictoc_svm_poly,
  svm_rbf = tictoc_svm_rbf,
  knn = tictoc_knn,
  rf = tictoc_rf,
  ensemble = tictoc_ensemble
)

models_rmse <- map_dfr(names(model_results), function(model_name) {
  mod <- model_results[[model_name]]
  runtime <- model_runtimes[[model_name]]$runtime
  
  if (inherits(mod, "tune_results")) {
    best <- show_best(mod, metric = "rmse", n = 1)
  } else {
    best <- collect_metrics(mod) %>% 
      filter(.metric == "rmse")
  }
  
  best %>%
    select(mean, std_err) %>%
    mutate(model = model_name, runtime = runtime)
})

ensemble_preds <- predict(ensemble_stack, new_data = airbnb_train) %>%
  bind_cols(airbnb_train)

ensemble_rmse <- ensemble_preds %>%
  metrics(truth = price_log10, estimate = .pred) %>%
  filter(.metric == "rmse") %>%
  mutate(model = "ensemble", runtime = model_runtimes$ensemble$runtime) %>%
  select(model, mean = .estimate, runtime) %>%
  mutate(std_err = NA_real_)  # Fill to match structure

# combine and sort
models_rmse <- bind_rows(models_rmse, ensemble_rmse) %>%
  arrange(mean) %>%
  rename(rmse = mean) %>%
  select(model, rmse, std_err, runtime)

save(models_rmse, file = here("results/models_rmse.rda"))


# after refining models -----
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
  rf = rf_tuned,
  `rf refined` = rf_tuned_refined,
  `bt refined` = bt2_tuned
)

model_runtimes <- list(
  baseline = tictoc_baseline,
  null = tictoc_null,
  en = tictoc_en_simple,
  bt = tictoc_bt_tuned,
  mars = tictoc_mars_simple,
  nn = tictoc_nn_tuned,
  svm_poly = tictoc_svm_poly,
  svm_rbf = tictoc_svm_rbf,
  knn = tictoc_knn,
  rf = tictoc_rf,
  ensemble = tictoc_ensemble,
  `rf refined` = tictoc_rf_refined,
  `bt refined` = tictoc_bt2_tuned,
  ensemble_refined = tictoc_ensemble2
)

models_rmse <- map_dfr(names(model_results), function(model_name) {
  mod <- model_results[[model_name]]
  runtime <- model_runtimes[[model_name]]$runtime
  
  if (inherits(mod, "tune_results")) {
    best <- show_best(mod, metric = "rmse", n = 1)
  } else {
    best <- collect_metrics(mod) %>% 
      filter(.metric == "rmse")
  }
  
  best %>%
    select(mean, std_err) %>%
    mutate(model = model_name, runtime = runtime)
})

ensemble_preds <- predict(ensemble_stack, new_data = airbnb_train) %>%
  bind_cols(airbnb_train)

ensemble_rmse <- ensemble_preds %>%
  metrics(truth = price_log10, estimate = .pred) %>%
  filter(.metric == "rmse") %>%
  mutate(model = "ensemble", runtime = model_runtimes$ensemble$runtime) %>%
  select(model, mean = .estimate, runtime) %>%
  mutate(std_err = NA_real_)  # Fill to match structure

ensemble_preds2 <- predict(ensemble_stack2, new_data = airbnb_train) %>%
  bind_cols(airbnb_train)

ensemble_rmse2 <- ensemble_preds2 %>%
  metrics(truth = price_log10, estimate = .pred) %>%
  filter(.metric == "rmse") %>%
  mutate(model = "ensemble refined", runtime = model_runtimes$ensemble_refined$runtime) %>%
  select(model, mean = .estimate, runtime) %>%
  mutate(std_err = NA_real_)  # Fill to match structure

# combine and sort
models_rmse2 <- bind_rows(models_rmse, ensemble_rmse, ensemble_rmse2) %>%
  arrange(mean) %>%
  rename(rmse = mean) %>%
  select(model, rmse, std_err, runtime)

save(models_rmse2, file = here("results/models_rmse2.rda"))


# metrics
#get_metrics <- function(tuned_result, runtime_data, model_name) {
#  best <- show_best(tuned_result, metric = "accuracy", n = 1)
#  
#  tibble(
#    model = model_name,
#    accuracy = best$mean,
#    std_err = best$std_err,
#    runtime_sec = runtime_data$runtime
#  )
#}

# results_tbl <- bind_rows(
#   get_metrics(tune_mars_basic, tictoc_mars_basic, "MARS", "Kitchen Sink"),
#   get_metrics(tune_mars_fe, tictoc_mars_fe, "MARS", "Feature Engineered"),
# ) |>
#   arrange(-accuracy)
# 
# save(results_tbl, file = here("results/results_tbl.rda"))



