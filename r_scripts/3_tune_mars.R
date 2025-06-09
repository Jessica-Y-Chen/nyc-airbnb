# Final Project ----
# Define, fit, and tune MARS model

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)
library(earth)
library(doParallel)
library(tictoc)

# handle common conflicts
tidymodels_prefer()

# set seed
set.seed(4515181)

# load resamples/folds & controls ----
load(here("data/airbnb_folds.rda"))

# load pre-processing/feature engineering/recipe ----
load(here("recipes/airbnb_recipe_mars.rda"))

# model specifications ----
mars_spec <- mars(  # multivariate adaptive regression splines
  num_terms = tune(),
  prod_degree = tune(),
  prune_method = "backward"
) %>%
  set_engine("earth") %>%
  set_mode("regression")

# define workflows ----
mars_wflow <- workflow() %>%
  add_model(mars_spec) %>%
  add_recipe(airbnb_recipe_mars)

# extract tuning parameters and define grid ----
mars_params <- hardhat::extract_parameter_set_dials(mars_spec)

mars_grid <- grid_regular(
  mars_params,
  levels = c(
    num_terms = 5,
    prod_degree = 2
  )
)

# parallel processing ----
ncores <- parallel::detectCores(logical = TRUE)
c3 <- makePSOCKcluster(ncores)
registerDoParallel(c3)

# fit workflow/model ----
tic.clearlog()
tic("MARS: MODEL_SIMPLE")

mars_tuned <- mars_wflow %>%
  tune_grid(
    resamples = airbnb_folds,
    grid = mars_grid,
    control = control_resamples(
      save_pred = TRUE,
      save_workflow = TRUE
    ),
    metrics = metric_set(rmse, mae, rsq)
  )

toc(log = TRUE)

# extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_mars_simple <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# stop parallel backend ----
stopCluster(c3)

# save tuned results ----
save(mars_tuned, tictoc_mars_simple, file = here("results/mars_tuned.rda"))

beepr::beep(8)
