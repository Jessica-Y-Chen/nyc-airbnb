# Final Project ----
# Define and fit ensemble model now includes rf as well

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)
library(doParallel)
library(stacks)
library(tictoc)

# handle common conflicts ----
tidymodels_prefer()

# set seed ----
set.seed(765921)

# load data ----
load(here("data/airbnb_folds.rda"))
load(here("data/airbnb_train.rda"))
load(here("data/airbnb_test.rda"))
load(here("results/bt_tuned.rda"))  
load(here("results/nn_tuned.rda"))  
load(here("results/mars_tuned.rda"))  
load(here("results/en_tuned.rda"))  
load(here("results/lm_fit.rda"))
load(here("results/rf_tuned.rda"))


# parallel processing ----
ncores <- parallel::detectCores(logical = TRUE)
c1 <- makePSOCKcluster(ncores)
registerDoParallel(c1)

# fit ensemble model ----
tic.clearlog()
tic("ENSEMBLE: MODEL_STACK")

blend_penalty <- c(10^(-6:-1), 0.5, 1, 1.5, 2)


ensemble_stack_blend = ensemble_stack <- stacks() %>%
  add_candidates(nn_tuned) %>%
  add_candidates(lm_fit) %>%
  add_candidates(en_tuned) %>%
  add_candidates(bt_tuned) %>%
  blend_predictions(penalty = blend_penalty, control = control_stack_grid())

save(ensemble_stack_blend, file = here("results/ensemble_stack_blend.rda"))

ensemble_blend_fig <- autoplot(ensemble_stack_blend, type = "weights") + 
  theme_minimal()

ggsave("plots/ensemble_blend_fig.png", ensemble_blend_fig)

ensemble_blend_fig2 <- autoplot(ensemble_stack_blend) + 
  theme_minimal()

ggsave("plots/ensemble_blend_fig2.png", ensemble_blend_fig2)

ensemble_stack <- stacks() %>%
  add_candidates(nn_tuned) %>%
  add_candidates(lm_fit) %>%
  add_candidates(en_tuned) %>%
  add_candidates(bt_tuned) %>%
  add_candidates(rf_tuned) %>%
  blend_predictions(penalty = blend_penalty, control = control_stack_grid()) %>%
  fit_members()

toc(log = TRUE)

# extract runtime info ----
time_log <- tic.log(format = FALSE)

tictoc_ensemble <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# stop parallel backend ----
stopCluster(c1)

# save ensemble model ----
save(ensemble_stack, tictoc_ensemble, file = here("results/ensemble_stack.rda"))

beepr::beep(8)
