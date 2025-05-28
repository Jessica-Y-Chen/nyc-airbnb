# L03 Variable Selection ----
# Define and fit svm poly to the lasso recipe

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
svm_poly_model <- svm_poly(
  mode = "regression",
  cost = tune(),
  degree = tune(),
  scale_factor = tune()
) |>
  set_engine("kernlab")

# define workflows ----
svm_poly_workflow <- workflow() |>
  add_model(svm_poly_model) |>
  add_recipe(recipe_lasso)

# hyperparameter tuning values ----
svm_poly_params <- extract_parameter_set_dials(svm_poly_model)

# regular grid of size 5
svm_poly_grid <- grid_space_filling(svm_poly_params, size = 20)
# svm_poly_grid_reg <- grid_regular(svm_poly_params, levels = 5)

# fit workflow/model ----
tic.clearlog() # clear log
tic("SVM-poly-rec1") # start clock

# tuning code in here
tune_svm_poly_rec1 <- svm_poly_workflow |>
  tune_grid(
    resamples = rideshare_folds,
    grid = svm_poly_grid,
    control = control_grid(save_workflow = TRUE),
    metrics = metric_set(rmse, mae)
  )

toc(log = TRUE) # stop clock

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_svm_poly_rec1 <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows & runtime info) ----
save(
  tune_svm_poly_rec1,
  tictoc_svm_poly_rec1,
  file = here("results/tune_svm_poly_rec1.rda")
)

