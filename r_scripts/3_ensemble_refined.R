# Final Project ----
# Define and fit ensemble model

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
load(here("results/bt2_tuned.rda"))  
load(here("results/nn_tuned.rda"))  
load(here("results/rf_tuned_refined.rda"))

# parallel processing ----
ncores <- parallel::detectCores(logical = TRUE)
c1 <- makePSOCKcluster(ncores)
registerDoParallel(c1)

# fit ensemble model ----
tic.clearlog()
tic("ENSEMBLE: MODEL_REFINED")

blend_penalty <- c(10^(-10:-1))

ensemble_stack_blend2 = ensemble_stack <- stacks() %>%
  add_candidates(nn_tuned) %>%
  add_candidates(bt2_tuned) %>%
  add_candidates(rf_tuned_refined) %>%
  blend_predictions(penalty = blend_penalty, control = control_stack_grid())

save(ensemble_stack_blend2, file = here("results/ensemble_stack_blend2.rda"))

ensemble_ref_blend_fig <- autoplot(ensemble_stack_blend2, type = "weights") + 
  theme_minimal()

ggsave("plots/ensemble_ref_blend_fig.png", ensemble_ref_blend_fig)

ensemble_ref_blend_fig2 <- autoplot(ensemble_stack_blend2) + 
  theme_minimal()

ggsave("plots/ensemble_ref_blend_fig2.png", ensemble_ref_blend_fig2)

ensemble_stack2 <- ensemble_stack_blend2 %>%
  fit_members()

toc(log = TRUE)

# extract runtime info ----
time_log <- tic.log(format = FALSE)

tictoc_ensemble2 <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# stop parallel backend ----
stopCluster(c1)

# save ensemble model ----
save(ensemble_stack2, tictoc_ensemble2, file = here("results/ensemble_stack2.rda"))

beepr::beep(8)
