# Final Project ----
# Define and fit MARS model

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)
library(doParallel)
library(earth)


# handle common conflicts
tidymodels_prefer()

# set seed
set.seed(765921)

# load resamples/folds & controls ----
load(here("data/airbnb_folds.rda"))
load(here("data/airbnb_train.rda"))

# load pre-processing/feature engineering/recipe ----
load(here("recipes/airbnb_recipe_bt.rda"))

# model specification ----
mars_spec <- mars(
  num_terms = tune(),       # number of terms (including intercept)
  prod_degree = tune()      # interaction degree: 1 = additive, 2 = pairwise, etc.
) |>
  set_engine("earth") |>
  set_mode("regression")

# define workflow ----
mars_wflow <- workflow() |>
  add_model(mars_spec) |>
  add_recipe(airbnb_recipe_bt)

# tuning grid ----
mars_params <- hardhat::extract_parameter_set_dials(mars_spec)

mars_grid <- grid_regular(mars_params, levels = c(
  num_terms = 5,
  prod_degree = 2
))

# parallel processing ----
ncores <- parallel::detectCores(logical = TRUE)
c2 <- makePSOCKcluster(ncores)
registerDoParallel(c2)

# fit model ----
mars_tuned <- mars_wflow |>
  tune_grid(
    resamples = airbnb_folds,
    grid = mars_grid,
    control = control_resamples(save_workflow = TRUE),
    metrics = metric_set(rmse, mae, rsq)
  )

stopCluster(c2)

# save model ----
save(mars_tuned, file = here("results/mars_tuned.rda"))

