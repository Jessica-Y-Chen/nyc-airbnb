# L06 Model Tuning ----
# Define and fit boosted tree model

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)
library(doMC)

# handle common conflicts
tidymodels_prefer()

# set seed
set.seed(765921)

# parallel processing ----
num_cores <- parallel::detectCores(logical = FALSE)
registerDoMC(cores = num_cores)

# load resamples, controls, & metrics ----
load(here("data/carseat_folds.rda"))
load(here("data/keep_wflow.rda"))
load(here("data/my_metrics.rda"))

# load pre-processing/feature engineering/recipe
load(here("recipes/carseat_recipe.rda"))

# model specifications ----
bt_spec <- boost_tree(
  trees = 250, # should tune this
  min_n = tune(),
  mtry = tune(),
  learn_rate = tune()
) |>
  set_engine("xgboost") |>
  set_mode("regression")

# define workflows ----
bt_wflow <- workflow() |>
  add_model(bt_spec) |>
  add_recipe(carseat_recipe)

save(bt_wflow, file = here("results/bt_wflow.rda"))

# hyperparameter tuning values ----
bt_params <- hardhat::extract_parameter_set_dials(bt_spec) |>
  update(
    mtry = mtry(c(1, 14)),
    learn_rate = learn_rate(c(-5, -0.2))
  )

# build tuning grid
bt_grid <- grid_regular(bt_params, levels = 5)

# fit workflows/models ----
bt_tuned <- bt_wflow |>
  tune_grid(
    resamples = carseat_folds,
    grid = bt_grid,
    control = keep_wflow,
    metrics = my_metrics
  )

# write out results (fitted/trained workflows) ----
save(bt_tuned, file = here("results/bt_tuned.rda"))



