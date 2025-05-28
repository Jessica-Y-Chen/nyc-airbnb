# Final Project ----
# Define and fit random forest model

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)
library(doParallel)

# handle common conflicts
tidymodels_prefer()

# set seed
set.seed(765921)

# load resamples/folds & controls ----
load(here("data/airbnb_folds.rda"))
load(here("data/airbnb_train.rda"))

# load pre-processing/feature engineering/recipe ----

