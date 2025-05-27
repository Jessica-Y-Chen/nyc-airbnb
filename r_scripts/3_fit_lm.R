# Final Project ----
# Define and fit linear model

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)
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
  add_recipe(melb_recipe_lm)

# parallel processing ----
parallel::detectCores(logical = FALSE)
c2 <- makePSOCKcluster(8)
registerDoParallel(c2)

# fit workflows/models ----
lm_fit <- lm_wflow %>%
  fit_resamples(
    resamples = melb_folds,
    control = keep_wflow,
    metrics = my_metrics  
  )

stopCluster(c2)

# write out results (fitted/trained workflows) ----
save(lm_fit, file = here("results/lm_fit.rda"))