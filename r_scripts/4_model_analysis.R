# Final Project ----
# rmse from baseline (null) and linear regression

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)
library(purrr)
library(stacks)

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
model_work <- as_workflow_set(
  `Baseline` = baseline_fit,
  `Null` = null_fit,
  `Linear` = lm_fit,
  `Elastic Net` = en_tuned,
  `Boosted Tree` = bt_tuned, 
  `Mars` = mars_tuned, 
  `Neural Networks` = nn_tuned, 
  `SVM Poly` = svm_poly_tuned,
  `SVM RBF` = svm_rbf_tuned,
  `K-Nearest Neighbors` = knn_tuned,
  `Random Forest` = rf_tuned
)

model_runtimes <- list(
  `Baseline` = tictoc_baseline,
  `Null` = tictoc_null,
  `Linear` = tictoc_lm_simple,
  `Elastic Net` = tictoc_en_simple,
  `Boosted Tree` = tictoc_bt_tuned,
  `Mars` = tictoc_mars_simple,
  `Neural Networks` = tictoc_nn_tuned,
  `SVM Poly` = tictoc_svm_poly,
  `SVM RBF` = tictoc_svm_rbf,
  `K-Nearest Neighbors` = tictoc_knn,
  `Random Forest` = tictoc_rf,
  `Ensemble` = tictoc_ensemble
)

model_table <- model_work %>%
  collect_metrics() %>%
  filter(.metric == "rmse") %>%
  slice_min(mean, by = wflow_id) %>%
  mutate(
    `Best Tuning Params` = map_chr(wflow_id, ~{
      
      if (.x %in% c("Boosted Tree", "K-Nearest Neighbors", "Elastic Net", "Random Forest", "Mars", "Neural Networks", "SVM Poly", "SVM RBF")) {
        best_params <- model_work %>%
          extract_workflow_set_result(.x) %>%
          select_best(metric = "rmse")
        
        best_params <- best_params[names(best_params) != ".config"]
        param_strings <- map2_chr(names(best_params), best_params, ~{
          if (.x == "learn_rate" | .x == "penalty" | .x == "cost" | .x == "scale_factor" | .x == "rbf_sigma") {
            sprintf("%s=%.4f", .x, .y)  # Format learn_rate to 4 decimal places
          } else {
            paste0(.x, "=", .y)
          }
        })
        
        paste(param_strings, collapse = ", ")
      } else {
        "None"
      }
    })
  ) %>%
  mutate(
    Runtime = map_dbl(wflow_id, ~ model_runtimes[[.x]]$runtime)
  ) %>%
  select(`Model Type` = wflow_id, `RMSE` = mean, `Standard Error` = std_err, Runtime, `Best Tuning Params`) %>%
  mutate(
    `RMSE` = round(`RMSE`, 4),
    `Standard Error` = round(`Standard Error`, 5)
  ) %>%
  arrange(`RMSE`) 

ensemble_preds <- predict(ensemble_stack, new_data = airbnb_train) %>%
  bind_cols(airbnb_train)

ensemble_rmse <- ensemble_preds %>%
  metrics(truth = price_log10, estimate = .pred) %>%
  filter(.metric == "rmse") %>%
  mutate(`Model Type` = "Ensemble", Runtime = model_runtimes$Ensemble$runtime, `Best Tuning Params` = "None") %>%
  select(`Model Type`, `RMSE` = .estimate, Runtime, `Best Tuning Params`) %>%
  mutate(std_err = NA_real_)  # Fill to match structure

# combine and sort
models_rmse <- bind_rows(model_table, ensemble_rmse) %>%
  arrange(`RMSE`) %>%
  select(`Model Type`, RMSE, `Standard Error`, Runtime, `Best Tuning Params`)

save(models_rmse, file = here("results/models_rmse.rda"))

# after refining models -----
# collect models
model_work <- as_workflow_set(
  `Baseline` = baseline_fit,
  `Null` = null_fit,
  `Linear` = lm_fit,
  `Elastic Net` = en_tuned,
  `Boosted Tree` = bt_tuned, 
  `Mars` = mars_tuned, 
  `Neural Networks` = nn_tuned, 
  `SVM Poly` = svm_poly_tuned,
  `SVM RBF` = svm_rbf_tuned,
  `K-Nearest Neighbors` = knn_tuned,
  `Random Forest` = rf_tuned,
  `Random Forest Refined` = rf_tuned_refined,
  `Boosted Tree Refined` = bt2_tuned
)

model_runtimes <- list(
  `Baseline` = tictoc_baseline,
  `Null` = tictoc_null,
  `Linear` = tictoc_lm_simple,
  `Elastic Net` = tictoc_en_simple,
  `Boosted Tree` = tictoc_bt_tuned,
  `Mars` = tictoc_mars_simple,
  `Neural Networks` = tictoc_nn_tuned,
  `SVM Poly` = tictoc_svm_poly,
  `SVM RBF` = tictoc_svm_rbf,
  `K-Nearest Neighbors` = tictoc_knn,
  `Random Forest` = tictoc_rf,
  `Ensemble` = tictoc_ensemble,
  `Random Forest Refined` = tictoc_rf_refined,
  `Boosted Tree Refined` = tictoc_bt2_tuned,
  `Ensemble Refined` = tictoc_ensemble2
)

model_table <- model_work %>%
  collect_metrics() %>%
  filter(.metric == "rmse") %>%
  slice_min(mean, by = wflow_id) %>%
  mutate(
    `Best Tuning Params` = map_chr(wflow_id, ~{
      
      if (.x %in% c("Boosted Tree", "K-Nearest Neighbors", "Elastic Net", "Random Forest", "Mars", "Neural Networks", "SVM Poly", "SVM RBF", "Random Forest Refined", "Boosted Tree Refined")) {
        best_params <- model_work %>%
          extract_workflow_set_result(.x) %>%
          select_best(metric = "rmse")
        
        best_params <- best_params[names(best_params) != ".config"]
        param_strings <- map2_chr(names(best_params), best_params, ~{
          if (.x == "learn_rate" | .x == "penalty" | .x == "cost" | .x == "scale_factor" | .x == "rbf_sigma") {
            sprintf("%s=%.4f", .x, .y)  # Format learn_rate to 4 decimal places
          } else {
            paste0(.x, "=", .y)
          }
        })
        
        paste(param_strings, collapse = ", ")
      } else {
        "None"
      }
    })
  ) %>%
  mutate(
    Runtime = map_dbl(wflow_id, ~ model_runtimes[[.x]]$runtime)
  ) %>%
  select(`Model Type` = wflow_id, `RMSE` = mean, `Standard Error` = std_err, Runtime, `Best Tuning Params`) %>%
  mutate(
    `RMSE` = round(`RMSE`, 4),
    `Standard Error` = round(`Standard Error`, 5)
  ) %>%
arrange(`RMSE`) 

ensemble_preds <- predict(ensemble_stack, new_data = airbnb_train) %>%
  bind_cols(airbnb_train)

ensemble_rmse <- ensemble_preds %>%
  metrics(truth = price_log10, estimate = .pred) %>%
  filter(.metric == "rmse") %>%
  mutate(`Model Type` = "Ensemble", Runtime = model_runtimes$Ensemble$runtime, `Best Tuning Params` = "None") %>%
  select(`Model Type`, `RMSE` = .estimate, Runtime, `Best Tuning Params`) %>%
  mutate(std_err = NA_real_)  # Fill to match structure

ensemble_preds2 <- predict(ensemble_stack2, new_data = airbnb_train) %>%
  bind_cols(airbnb_train)

ensemble_rmse2 <- ensemble_preds2 %>%
  metrics(truth = price_log10, estimate = .pred) %>%
  filter(.metric == "rmse") %>%
  mutate(`Model Type` = "Ensemble Refined", Runtime = model_runtimes$`Ensemble Refined`$runtime, `Best Tuning Params` = "None") %>%
  select(`Model Type`, `RMSE` = .estimate, Runtime, `Best Tuning Params`) %>%
  mutate(std_err = NA_real_)  # Fill to match structure


# combine and sort
models_rmse2 <- bind_rows(model_table, ensemble_rmse, ensemble_rmse2) %>%
  arrange(`RMSE`) %>%
  select(`Model Type`, RMSE, `Standard Error`, Runtime, `Best Tuning Params`)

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



