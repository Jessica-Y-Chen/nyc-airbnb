# Final Project ----
# Initial data checks, data splitting, & data folding

# load packages ----
library(tidyverse)
library(tidymodels)
library(patchwork)
library(here)

# handle common conflicts
tidymodels_prefer()

# set seed ----
set.seed(567309)

# load data ----
airbnb_data <- read_csv(here("data/nyc_airbnb.csv"))

# EDA ----
tibble(
  `Total Observations` = nrow(airbnb_data),
  `Total Variables` = ncol(airbnb_data),
  `Numeric Variables` = airbnb_data %>% select(where(is.numeric)) %>% ncol(),
  `Categorical Variables` = airbnb_data %>% select(where(is.character)) %>% ncol(),
  `Missing Values` = sum(is.na(airbnb_data))
)

tibble(Variable = names(sapply(airbnb_data, function(x) sum(is.na(x)))), `Missing Count` = sapply(airbnb_data, function(x) sum(is.na(x)))) %>% 
  filter(`Missing Count` > 0)

# target variable eda ----


# splitting & folds ----
