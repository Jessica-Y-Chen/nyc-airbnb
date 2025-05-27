# Final Project ----
# Define and fit null & baseline models

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)
library(doParallel)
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
null_fit <-
  null_wflow %>%
  fit_resamples(
    resamples = airbnb_folds,
    control = control_resamples(save_workflow = TRUE)
  )

stopCluster(c1)

# write out results ----
save(null_fit, file = here("results/null_fit.rda"))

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
baseline_fit <-
  baseline_wflow %>%
  fit_resamples(
    resamples = airbnb_folds,
    control = control_resamples(save_workflow = TRUE)
  )

stopCluster(c1)

# write out results ----
save(baseline_fit, file = here("results/baseline_fit.rda"))