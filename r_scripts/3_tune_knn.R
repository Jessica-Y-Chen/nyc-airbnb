# Final Project ----
# Define and tune knn model

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)
library(doParallel)
library(kknn)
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
load(here("recipes/airbnb_recipe_knn.rda"))

# model specifications ----
knn_spec <- nearest_neighbor(neighbors = tune()) %>% 
  set_engine("kknn") %>% 
  set_mode("regression")

# define workflow ----
knn_wflow <- workflow() %>% 
  add_recipe(airbnb_recipe_knn) %>% 
  add_model(knn_spec)

# hyperparameter tuning values ----
# Extract parameter set from KNN specification
knn_params <- hardhat::extract_parameter_set_dials(knn_spec)
# no need to update parameters as neighbors has defaults

# build the tuning grid 
knn_grid <- grid_space_filling(knn_params, size = 20)

# parallel processing ----
ncores <- parallel::detectCores(logical = TRUE)
#c1 <- makePSOCKcluster(ncores)
#registerDoParallel(c1)
registerDoMC(cores = ncores) # for mac

# fit workflows/models ----
tic.clearlog() # clear log
tic("KNN: MODEL") # start clock

knn_tuned <- 
  knn_wflow %>%
  tune_grid(
    resamples = airbnb_folds,
    grid = knn_grid,
    control = control_resamples(save_workflow = TRUE, save_pred = TRUE),
    metrics = metric_set(rmse, mae, rsq)
  )

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_knn <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

#stopCluster(c1)

# write out results ----
save(knn_tuned, tictoc_knn, file = here::here("results/knn_tuned.rda"))
