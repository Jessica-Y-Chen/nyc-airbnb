# Final Project ----
# Define and fit MARS model

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)
library(doParallel)

# handle common conflicts
tidymodels_prefer()

# set seed
set.seed(568973165785)

# load resamples/folds & controls ----
load(here("data/airbnb_folds.rda"))
load(here("data/airbnb_train.rda"))

# load pre-processing/feature engineering/recipe ----
load(here("recipes/airbnb_recipe_.rda"))

# model specifications ----
mars_spec <- mars(
  num_terms = tune(),   # max number of terms (including intercept)
  prod_degree = tune(), # max interaction degree
  prune_method = "backward"  # common choice for feature pruning
) |>
  set_engine("earth") |>
  set_mode("regression")

# define workflows ----
mars_wflow <- workflow() |>
  add_model(mars_spec) |>
  add_recipe(airbnb_recipe_mars)

# hyperparameter tuning values ----
mars_params <- hardhat::extract_parameter_set_dials(mars_spec)

# build tuning grid
mars_grid <- grid_regular(mars_params, levels = c(
  num_terms = 5,
  prod_degree = 2
))

# parallel processing ----
ncores <- parallel::detectCores(logical = TRUE)
c1 <- makePSOCKcluster(ncores)
registerDoParallel(c1)

# fit workflows/models ----
mars_tuned <- mars_wflow |>
  tune_grid(
    resamples = airbnb_folds,
    grid = mars_grid,
    control = control_resamples(
      save_workflow = TRUE, 
      save_pred = TRUE ),
    metrics = metric_set(rmse, mae, rsq)
  )

stopCluster(c1)

# write out results (fitted/trained workflows) ----
save(mars_tuned, file = here("results/mars_tuned.rda"))

