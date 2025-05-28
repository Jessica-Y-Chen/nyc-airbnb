# L03 Variable Selection ----
# Define and fit svm radial basis function to the lasso recipe

# Load package(s) ----
library(tidyverse)
library(tidymodels)
library(here)
library(tictoc)
library(doMC)

# Handle conflicts
tidymodels_prefer()

# parallel processing ----
num_cores <- parallel::detectCores(logical = TRUE)
registerDoMC(cores = num_cores)

# load resamples ----
load(here("data-splitting/rideshare_folds.rda"))

# load preprocessing/recipe ----
load(here("recipes/recipe_lasso.rda"))

# model specifications ----
svm_rbf_model <- svm_rbf(
  mode = "regression",
  cost = tune(),
  rbf_sigma = tune()
) |>
  set_engine("kernlab")

# define workflows ----
svm_rbf_workflow <- workflow() |>
  add_model(svm_rbf_model) |>
  add_recipe(recipe_lasso)

# hyperparameter tuning values ----
svm_rbf_params <- extract_parameter_set_dials(svm_rbf_model)

# regular grid of size 5
svm_rbf_grid <- grid_space_filling(svm_rbf_params, size = 20)
# svm_poly_grid_reg <- grid_regular(svm_poly_params, levels = 5)

# fit workflow/model ----
tic.clearlog() # clear log
tic("SVM-rbf-rec1") # start clock

# tuning code in here
tune_svm_rbf_rec1 <- svm_rbf_workflow |>
  tune_grid(
    resamples = rideshare_folds,
    grid = svm_rbf_grid,
    control = control_grid(save_workflow = TRUE),
    metrics = metric_set(rmse, mae)
  )

toc(log = TRUE) # stop clock

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_svm_rbf_rec1 <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows & runtime info) ----
save(
  tune_svm_rbf_rec1,
  tictoc_svm_rbf_rec1,
  file = here("results/tune_svm_rbf_rec1.rda")
)

