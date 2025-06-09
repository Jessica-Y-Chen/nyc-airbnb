# Final Project ----
# Define and fit ensemble model

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)
library(doParallel)
library(stacks)

# handle common conflicts
tidymodels_prefer()

# set seed
set.seed(765921)

# load data ----
load(here("data/airbnb_folds.rda"))
load(here("data/airbnb_train.rda"))
load(here("data/airbnb_test.rda"))
load(here("results/bt_tuned.rda"))  
load(here("results/nn_tuned.rda"))  
load(here("results/en_tuned.rda"))  
load(here("results/lm_fit.rda"))

# parallel 

ncores <- parallel::detectCores(logical = TRUE)
c1 <- makePSOCKcluster(ncores)
registerDoParallel(c1)


# fit ----
ensemble_fit <- stacks() %>%
  add_candidates(nn_tuned) %>%
  add_candidates(lm_fit) %>%
  add_candidates(en_tuned) %>%
  blend_predictions() %>%
  fit_members()

stopCluster(c1)


save(ensemble_fit, file = here("results/ensemble_fit.rda"))
beepr::beep(8)


ensemble_preds <- predict(ensemble_fit, new_data = test_data) %>%
  bind_cols(test_data)





