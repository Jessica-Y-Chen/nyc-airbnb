# Final Project ----
# Final model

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

# load resamples/folds & controls ----
load(here("data/airbnb_folds.rda"))
load(here("data/airbnb_train.rda"))
load(here("data/airbnb_test.rda"))
load(here("results/ensemble_stack2.rda"))

ensemble_pred_final <- predict(ensemble_stack2, new_data = airbnb_test) %>%
  bind_cols(airbnb_test %>% select(price, price_log10)) %>%
  mutate(
    pred_price = 10^.pred
  )

save(ensemble_pred_final, file = here("results/ensemble_pred_final.rda"))

ensemble_pred_final %>%
  metrics(truth = price_log10, estimate = .pred) %>%
  filter(.metric == "rmse")

ensemble_pred_final %>%
  metrics(truth = price, estimate = pred_price) %>%
  filter(.metric == "rmse")
