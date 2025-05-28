# Final Project ----
# Define and fit svm poly

# Load package(s) ----
library(tidyverse)
library(tidymodels)
library(here)
library(doParallel)

# Handle conflicts
tidymodels_prefer()

# load resamples ----
load(here("data/airbnb_folds.rda"))

# load preprocessing/recipe ----
load(here("recipes/airbnb_recipe_lm.rda"))

# model specifications ----
svm_poly_model <- svm_poly(
  mode = "regression",
  cost = tune(),
  degree = tune(),
  scale_factor = tune()
) |>
  set_engine("kernlab")

# define workflows ----
svm_poly_workflow <- workflow() |>
  add_model(svm_poly_model) |>
  add_recipe(airbnb_recipe_lm)

# hyperparameter tuning values ----
svm_poly_params <- extract_parameter_set_dials(svm_poly_model)

# regular grid of size 5
svm_poly_grid <- grid_space_filling(svm_poly_params, size = 20)
# svm_poly_grid_reg <- grid_regular(svm_poly_params, levels = 5)

# parallel processing ----
ncores <- parallel::detectCores(logical = TRUE)
c1 <- makePSOCKcluster(ncores)
registerDoParallel(c1)

# fit workflow/model ----
tune_svm_poly <- svm_poly_workflow |>
  tune_grid(
    resamples = airbnb_folds,
    grid = svm_poly_grid,
    control = control_grid(save_workflow = TRUE),
    metrics = metric_set(rmse, mae, rsq)
  )

# Tuning/fitting ----
# svm_res <-
#   svm_wflow |>
#   tune_grid(
#     resamples = wildfires_folds,
#     grid = svm_grid,
# # if using in ensemble
#     control = stacks::control_stack_grid()
#   )

stopCluster(c1)

# write out results (fitted/trained workflows & runtime info) ----
save(tune_svm_poly, file = here("results/tune_svm_poly.rda"))

beepr::beep(8)
