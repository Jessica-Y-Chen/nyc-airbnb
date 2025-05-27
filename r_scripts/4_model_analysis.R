# Final Project ----
# rmse from baseline (null) and linear regression

# load packages ----
library(dplyr)
library(purrr)

# collect models
model_results <- list(
  null = null_fit
)

# model's rmse mean and std err
rmse_table <- map_dfr(model_results, ~collect_metrics(.x), .id = "model") %>%
  filter(.metric == "rmse") %>%
  select(model, mean, std_err)