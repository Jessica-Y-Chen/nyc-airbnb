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
load(here("results/bt_tuned.rda"))

# load pre-processing/feature engineering/recipe ----
load(here("recipes/airbnb_recipe_bt2.rda"))

bt_param_results <- autoplot(bt_tuned, metric = "rmse") + theme_minimal()

ggsave(filename = here::here("plots/bt_param_results.png"),
       plot = bt_param_results,
       width = 5,
       height = 3.5)

best_bt_param_results <- show_best(bt_tuned, metric = "rmse")

save(best_bt_param_results, file = here("results/best_bt_param_results.rda"))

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
bt2_wflow <- workflow() |>
  add_model(bt_spec) |>
  add_recipe(airbnb_recipe_bt2)

# hyperparameter tuning values ----
bt2_params <- hardhat::extract_parameter_set_dials(bt_spec) |>
  update(
    trees = trees(c(400, 3000)),                
    min_n = min_n(c(5, 50)),                  
    mtry = mtry(c(1, 234)),
    learn_rate = learn_rate(c(-3, -0.1)) 
  )

# build tuning grid
bt2_grid <- grid_space_filling(bt2_params, size = 20)

# parallel processing ----
ncores <- parallel::detectCores(logical = TRUE)
c1 <- makePSOCKcluster(ncores)
registerDoParallel(c1)

# fit workflows/models ----
tic.clearlog() # clear log
tic("Refined Boosted Tree") # start clock

bt2_tuned <- bt2_wflow %>%
  tune_grid(
    resamples = airbnb_folds,
    grid = bt2_grid,
    control = control_grid(
      save_workflow = TRUE,
      save_pred = TRUE
    ),
    metrics = metric_set(rmse, mae, rsq)
  )

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_bt2_tuned <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

stopCluster(c1)

# write out results (fitted/trained workflows) ----
save(bt2_tuned, tictoc_bt2_tuned, file = here("results/bt2_tuned.rda"))

load(here("results/bt2_tuned.rda"))

bt2_tuned_plot <- autoplot(bt2_tuned, metric = "rmse") + theme_minimal()

ggsave("plots/bt2_tuned_plot.png", bt2_tuned_plot)
