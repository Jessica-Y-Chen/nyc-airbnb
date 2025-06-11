# Final Project ----
# Define and fit boosted tree model

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)
library(tictoc)
library(doParallel)

# handle common conflicts
tidymodels_prefer()

# set seed
set.seed(765921)

# load resamples/folds & controls ----
load(here("data/airbnb_folds.rda"))
load(here("data/airbnb_train.rda"))

# load pre-processing/feature engineering/recipe ----
load(here("recipes/airbnb_recipe_bt.rda"))

# model specifications ----
bt_spec <- boost_tree(
  trees = tune(),
  min_n = tune(),
  mtry = tune(),
  learn_rate = tune()
) |>
  set_engine("xgboost") |>
  set_mode("regression")

# define workflows ----
bt_wflow <- workflow() |>
  add_model(bt_spec) |>
  add_recipe(airbnb_recipe_bt)

# hyperparameter tuning values ----
bt_params <- hardhat::extract_parameter_set_dials(bt_spec) |>
  update(
    mtry = finalize(mtry(), airbnb_train),
    learn_rate = learn_rate(range = c(-5, -0.2))
  )

# build tuning grid
bt_grid <- grid_regular(bt_params, levels = c(
  trees = 5,
  min_n = 4,
  mtry = 4,
  learn_rate = 6
))

# parallel processing ----
ncores <- parallel::detectCores(logical = TRUE)
c1 <- makePSOCKcluster(ncores)
registerDoParallel(c1)

# fit workflows/models ----
tic.clearlog() # clear log
tic("Boosted Tree") # start clock

bt_tuned <- bt_wflow %>%
  tune_grid(
    resamples = airbnb_folds,
    control = control_grid(
      save_workflow = TRUE,
      save_pred = TRUE
    ),
    metrics = metric_set(rmse, mae, rsq)
  )

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_bt_tuned <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

stopCluster(c1)

# write out results (fitted/trained workflows) ----
save(bt_tuned, tictoc_bt_tuned, file = here("results/bt_tuned.rda"))

bt_tuned_plot <- autoplot(bt_tuned)

save(bt_tuned_plot, file = here("images/bt_tuned_plot.rda"))
