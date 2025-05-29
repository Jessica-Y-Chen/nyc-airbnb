# Final Project ----
# Define, fit, and tune elastic net model

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)
library(doParallel)

# handle common conflicts
tidymodels_prefer()

# set seed
set.seed(340934)

# load resamples/folds & controls ----
load(here("data/airbnb_folds.rda"))

# load pre-processing/feature engineering/recipe ----
load(here("recipes/airbnb_recipe_lm.rda"))

# model specifications ----
en_spec <-
  linear_reg(
    penalty = tune(),
    mixture = tune()
  ) %>%
  set_engine("glmnet") %>%
  set_mode("regression")

# define workflows ----
en_wflow <-
  workflow() %>%
  add_model(en_spec) %>%
  add_recipe(airbnb_recipe_lm)

# hyperparameter tuning values ----
hardhat::extract_parameter_set_dials(en_spec)

en_params <- hardhat::extract_parameter_set_dials(en_spec) %>%
  update(
    penalty = penalty(c(-3, 0)),
    mixture = mixture(c(0, 1))
  )

en_grid <- grid_regular(en_params, levels = c(penalty = 10, mixture = 21))

# parallel processing ----
ncores <- parallel::detectCores(logical = TRUE)
c1 <- makePSOCKcluster(ncores)
registerDoParallel(c1)

# fit workflow/model ----
en_tuned <- en_wflow %>%
  tune_grid(
    resamples = airbnb_folds,
    grid = en_grid,
    control = control_resamples(
      save_pred = TRUE,
      save_workflow = TRUE
    ),
    metrics = metric_set(rmse, mae, rsq)
  )

stopCluster(c1)

# write out results (fitted/trained workflows) ----
save(en_tuned, file = here("results/en_tuned.rda"))


beepr::beep(8)
