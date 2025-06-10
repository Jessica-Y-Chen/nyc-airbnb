# Final Project ----
# Define and fit a more refined random forest model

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
load(here("results/rf_tuned.rda"))

# load refined pre-processing/feature engineering/recipe ----
load(here("recipes/airbnb_recipe_rf2.rda"))

# explore previous rf model's parameters and save ----
rf_param_results <- autoplot(rf_tuned, metric = "rmse")

ggsave(filename = here::here("plots/rf_param_results.png"),
       plot = rf_param_results,
       width = 5,
       height = 3.5)

best_rf_param_results <- show_best(rf_tuned, metric = "rmse")

save(best_rf_param_results, file = here("results/best_rf_param_results.rda"))

# model specifications ----
rf_spec_refined <- rand_forest(
  trees = tune(),
  min_n = tune(),
  mtry = tune()
) %>%
  set_engine("ranger") %>%
  set_mode("regression")

# define workflows ----
rf_wflow_refined <- workflow() %>%
  add_model(rf_spec_refined) %>%
  add_recipe(airbnb_recipe_rf2)

# hyperparameter tuning values ----
rf_params_refined <- hardhat::extract_parameter_set_dials(rf_spec_refined) %>%
  update(
    trees = trees(c(300, 1000)),                
    min_n = min_n(c(2, 29)),                  
    mtry = mtry(c(5, 15))  
  )

# build tuning grid
rf_grid_refined <- grid_space_filling(rf_params_refined, size = 40)

# parallel processing ----
ncores <- parallel::detectCores(logical = TRUE)
#c1 <- makePSOCKcluster(ncores)
#registerDoParallel(c1)
registerDoMC(cores = ncores) # for mac

# fit workflows/models ----
tic.clearlog() # clear log
tic("RF: REFINED MODEL") # start clock

rf_tuned_refined <- rf_wflow_refined |>
  tune_grid(
    resamples = airbnb_folds,
    grid = rf_grid_refined,
    control = control_resamples(save_workflow = TRUE, save_pred = TRUE),
    metrics = metric_set(rmse, mae, rsq)
  )

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_rf_refined <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

#stopCluster(c1)

# Save tuned results ----
save(rf_tuned_refined, tictoc_rf_refined, file = here("results/rf_tuned_refined.rda"))
