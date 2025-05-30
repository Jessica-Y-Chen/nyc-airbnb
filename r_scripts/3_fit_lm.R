# Final Project ----
# Define and fit linear model

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)
library(doParallel)
library(doParallel)

# handle common conflicts
tidymodels_prefer()

# load resamples, controls, & metrics ----
load(here("data/airbnb_folds.rda"))

# load pre-processing/feature engineering/recipe
load(here("recipes/airbnb_recipe_lm.rda"))

# model specifications ----
lm_spec <- 
  linear_reg() |> 
  set_engine("lm") |> 
  set_mode("regression") 

# define workflows ----
lm_wflow <-
  workflow() %>%
  add_model(lm_spec) %>%
  add_recipe(airbnb_recipe_lm)

# parallel processing ----
ncores <- parallel::detectCores(logical = TRUE)
# registerDoMC(cores = ncores) # for mac
c1 <- makePSOCKcluster(ncores)
registerDoParallel(c1)

# fit workflows/models ----
lm_fit <- lm_wflow %>%
  fit_resamples(
    resamples = airbnb_folds,
    control = control_resamples(
      save_workflow = TRUE,
      save_pred = TRUE
      ),
    metrics = metric_set(rmse, mae, rsq)
  )

stopCluster(c1)

# write out results (fitted/trained workflows) ----
save(lm_fit, file = here("results/lm_fit.rda"))
