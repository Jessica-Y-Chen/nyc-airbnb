# Final Project ----
# Define and fit random forest model

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)
library(doParallel)
library(doMC)
library(tictoc)

# handle common conflicts
tidymodels_prefer()

# set seed
set.seed(765921)

# load resamples/folds & controls ----
load(here("data/airbnb_folds.rda"))
load(here("data/airbnb_train.rda"))

# load pre-processing/feature engineering/recipe ----
load(here("recipes/airbnb_recipe_rf.rda"))

# model specifications ----
rf_spec <- rand_forest(
  trees = tune(),
  min_n = tune(),
  mtry = tune()
) %>%
  set_engine("ranger") %>%
  set_mode("regression")

# define workflows ----
rf_wflow <- workflow() %>%
  add_model(rf_spec) %>%
  add_recipe(airbnb_recipe_rf)

# hyperparameter tuning values ----
rf_params <- hardhat::extract_parameter_set_dials(rf_spec) %>%
  update(
    trees = trees(c(50, 1000)),               # Range from 50 to 1000 trees
    min_n = min_n(c(2, 50)),                  # Range from 2 to 50 for minimum samples per split
    mtry = mtry(c(1, ncol(airbnb_train) - 1))  # Range from 1 to the total number of features
  )

# build tuning grid
rf_grid <- grid_space_filling(rf_params, size = 20)

# parallel processing ----
ncores <- parallel::detectCores(logical = TRUE)
#c1 <- makePSOCKcluster(ncores)
#registerDoParallel(c1)
registerDoMC(cores = ncores) # for mac

# fit workflows/models ----
tic.clearlog() # clear log
tic("RF: MODEL") # start clock

rf_tuned <- rf_wflow |>
  tune_grid(
    resamples = airbnb_folds,
    grid = rf_grid,
    control = control_resamples(save_workflow = TRUE, save_pred = TRUE),
    metrics = metric_set(rmse, mae, rsq)
  )

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_rf <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

#stopCluster(c1)

# Save tuned results ----
save(rf_tuned, tictoc_rf, file = here("results/rf_tuned.rda"))
