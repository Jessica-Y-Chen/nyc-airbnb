# Final Project ----
# Mars model

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)
library(parallel)
library(doSNOW)
 
# parallel processing
num_cores <- parallel::detectCores(logical= TRUE)
registerDoSNOW(cores = num_cores - 1)
