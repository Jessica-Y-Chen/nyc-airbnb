# Final Project ----
# Define and fit null & baseline models

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)
library(doParallel)
library(tictoc)
#library(doMC)

# handle common conflicts
tidymodels_prefer()

# load resamples and controls
load(here("data/airbnb_folds.rda"))

# load recipe/preprocessing
load(here("recipes/airbnb_recipe_null.rda"))

# Null Model ----

# model spec ----
null_spec <-
  null_model() %>%
  set_mode("regression") %>%
  set_engine("parsnip")

# define workflows ----
null_wflow <-
  workflow() %>%
  add_model(null_spec) %>%
  add_recipe(airbnb_recipe_null)

# parallel processing ----
ncores <- parallel::detectCores(logical = TRUE)
#registerDoMC(cores = ncores) # for mac
c1 <- makePSOCKcluster(ncores)
registerDoParallel(c1)

# fit workflow/model ----
tic.clearlog() # clear log
tic("NULL: MODEL") # start clock

null_fit <-
  null_wflow %>%
  fit_resamples(
    resamples = airbnb_folds,
    control = control_resamples(save_workflow = TRUE)
  )

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_null <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

stopCluster(c1)

# write out results ----
save(null_fit, tictoc_null, file = here("results/null_fit.rda"))

# Baseline ----

# model spec ----
baseline_spec <-
  linear_reg() %>%
  set_mode("regression") %>%
  set_engine("lm")

# define workflows ----
baseline_wflow <-
  workflow() %>%
  add_model(baseline_spec) %>%
  add_recipe(airbnb_recipe_null)

# parallel processing ----
ncores <- parallel::detectCores(logical = TRUE)
c1 <- makePSOCKcluster(ncores)
registerDoParallel(c1)

# fit workflow/model ----
tic.clearlog() # clear log
tic("BASELINE: MODEL") # start clock

baseline_fit <-
  baseline_wflow %>%
  fit_resamples(
    resamples = airbnb_folds,
    control = control_resamples(save_workflow = TRUE)
  )

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_baseline <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

stopCluster(c1)

# write out results ----
save(baseline_fit, tictoc_baseline, file = here("results/baseline_fit.rda"))