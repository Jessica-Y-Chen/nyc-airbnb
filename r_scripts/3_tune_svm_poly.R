# Final Project ----
# Define and fit svm poly

# Load package(s) ----
library(tidyverse)
library(tidymodels)
library(here)
library(doParallel)

# Handle conflicts
tidymodels_prefer()

# parallel processing ----
num_cores <- parallel::detectCores(logical = TRUE)
registerDoMC(cores = num_cores)

# load resamples ----
load(here("data/airbnb_folds.rda"))

# load preprocessing/recipe ----
load(here("recipes/recipe_lasso.rda"))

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
  add_recipe(recipe_lasso)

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
    resamples = rideshare_folds,
    grid = svm_poly_grid,
    control = control_grid(save_workflow = TRUE),
    metrics = metric_set(rmse, mae, rsq)
  )

stopCluster(c1)

# write out results (fitted/trained workflows & runtime info) ----
save(tune_svm_poly, file = here("results/tune_svm_poly.rda"))


# L07 Ensemble Models ----
# Tune SVM RBF model

# Load package(s) ----
library(tidyverse)
library(tidymodels)
library(here)
library(future)

# Handle common conflicts
tidymodels_prefer()

# parallel processing ----
plan(multisession)

# load required objects ----
load("recipes/wildfires_recipe.rda")
load("data/wildfires_folds.rda")

# model specification ----
svm_spec <-
  svm_rbf(
    cost = tune(),
    rbf_sigma = tune()
  ) |>
  set_mode("regression") |>
  set_engine("kernlab")

# # check tuning parameters
# hardhat::extract_parameter_set_dials(svm_spec)

# set-up tuning grid ----
svm_params <- hardhat::extract_parameter_set_dials(svm_spec)

# define grid
svm_grid <- grid_regular(svm_params, levels = 5)

# workflow ----
svm_wflow <-
  workflow() |>
  add_model(svm_spec) |>
  add_recipe(wildfires_recipe)

# Tuning/fitting ----
svm_res <-
  svm_wflow |>
  tune_grid(
    resamples = wildfires_folds,
    grid = svm_grid,
    control = stacks::control_stack_grid()
  )

# Write out results & workflow
save(svm_res, file = here("results/svm_res.rda"))

