# Final Project ----
# Define and fit linear model

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)
library(doParallel)
library(tictoc)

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
tic.clearlog() # clear log
tic("LM: MODEL_SIMPLE") # start clock

lm_fit <- lm_wflow %>%
  fit_resamples(
    resamples = airbnb_folds,
    control = control_resamples(
      save_workflow = TRUE,
      save_pred = TRUE
      ),
    metrics = metric_set(rmse, mae, rsq)
  )

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_lm_simple <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

stopCluster(c1)

# write out results (fitted/trained workflows) ----
save(lm_fit, tictoc_lm_simple, file = here("results/lm_fit.rda"))

