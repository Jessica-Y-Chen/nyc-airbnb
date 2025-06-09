# Final Project ----
# Define, fit, and tune neural network model

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)
library(tictoc)
library(doParallel)
library(tictoc)

# handle common conflicts
tidymodels_prefer()

# set seed
set.seed(4515181)

# load resamples/folds & controls ----
load(here("data/airbnb_folds.rda"))

# load pre-processing/feature engineering/recipe ----
load(here("recipes/airbnb_recipe_nn.rda"))

# model specifications ----
nn_spec <- mlp(
  hidden_units = tune(),
  penalty = tune(),
  epochs = tune()
) %>%
  set_engine("nnet") %>%
  set_mode("regression")

# define workflows ----
nn_wflow <- workflow() %>%
  add_model(nn_spec) %>%
  add_recipe(airbnb_recipe_nn)

# extract tuning parameters and define grid ----
nn_params <- hardhat::extract_parameter_set_dials(nn_spec)

nn_grid <- grid_regular(
  nn_params,
  levels = c(
    hidden_units = 3, 
    penalty = 4,      
    epochs = 3
  )
)

<<<<<<< HEAD
# parallel processing ----
ncores <- parallel::detectCores(logical = TRUE)
c2 <- makePSOCKcluster(ncores)
registerDoParallel(c2)

# fit workflow/model ----
tic.clearlog()
tic("NN: MODEL_SIMPLE")
=======
# Fit model with resamples ----
tic.clearlog() # clear log
tic("Neural Network") # start clock
>>>>>>> 5e8472e55ee93c0426da4d2f1770dbdeaba66e23

nn_tuned <- nn_wflow %>%
  tune_grid(
    resamples = airbnb_folds,
    grid = nn_grid,
<<<<<<< HEAD
    control = control_resamples(
      save_pred = TRUE,
=======
    control = control_grid(
      save_pred = TRUE,      
>>>>>>> 5e8472e55ee93c0426da4d2f1770dbdeaba66e23
      save_workflow = TRUE
    ),
    metrics = metric_set(rmse, mae, rsq)
  )

toc(log = TRUE)
<<<<<<< HEAD

# extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_nn_simple <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# stop parallel backend ----
stopCluster(c2)

# save tuned results ----
save(nn_tuned, tictoc_nn_simple, file = here("results/nn_tuned.rda"))

beepr::beep(8)
=======

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_nn_tuned <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# Stop parallel backend ----
stopCluster(cl)

# Save tuned results ----
save(nn_tuned, tictoc_nn_tuned, file = here("results/nn_tuned.rda"))
>>>>>>> 5e8472e55ee93c0426da4d2f1770dbdeaba66e23
