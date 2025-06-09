# Neural Network Model for Final Project ----

# Load required packages ----
library(tidyverse)
library(tidymodels)
library(here)
library(tictoc)
library(doParallel)

# Handle conflicts
tidymodels_prefer()

# Set seed for reproducibility
set.seed(4515181)

# Load preprocessed data and resamples ----
load(here("data/airbnb_train.rda"))
load(here("data/airbnb_folds.rda"))
load(here("recipes/airbnb_recipe_nn.rda"))  # Preprocessing recipe

# Set up parallel processing ----
ncores <- parallel::detectCores(logical = TRUE)
cl <- makePSOCKcluster(ncores)
registerDoParallel(cl)

# Define model specification ----
nn_spec <- mlp(
  hidden_units = tune(),   # number of hidden units
  penalty = tune(),        # L2 regularization
  epochs = tune()          # training iterations
) %>%
  set_engine("nnet") %>%
  set_mode("regression")

# Define workflow ----
nn_wflow <- workflow() %>%
  add_model(nn_spec) %>%
  add_recipe(airbnb_recipe_nn)

# Extract parameter set (updated method) ----
nn_params <- hardhat::extract_parameter_set_dials(nn_spec)

# Define tuning grid ----
nn_grid <- grid_regular(
  nn_params,
  levels = c(
    hidden_units = 3, 
    penalty = 4,      
    epochs = 3      
  )
)

# Fit model with resamples ----
tic.clearlog() # clear log
tic("Neural Network") # start clock

nn_tuned <- nn_wflow %>%
  tune_grid(
    resamples = airbnb_folds,
    grid = nn_grid,
    control = control_grid(
      save_pred = TRUE,      
      save_workflow = TRUE
    ),
    metrics = metric_set(rmse, mae, rsq)
  )

toc(log = TRUE)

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
