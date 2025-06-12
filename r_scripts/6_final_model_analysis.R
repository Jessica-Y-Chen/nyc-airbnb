# Final Project ----
# Final model analysis

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)
library(doParallel)
library(stacks)

# load data
load(here("data/airbnb_test.rda"))
load(here("results/ensemble_pred_final.rda"))


# model analysis ----
ensemble_pred_final <- ensemble_pred_final %>%
  mutate(
    within_10_percent = abs(.pred - price_log10) / price_log10 <= 0.10
  )

prop_10 <- mean(ensemble_pred_final$within_10_percent)

ensemble_metrics_log <- tibble(
  Metric = c("RMSE", "MAE", "R²", "MAPE", "Proportion within 10%"),
  Value = round(c(
    rmse(ensemble_pred_final, truth = price_log10, estimate = .pred)$.estimate,
    mae(ensemble_pred_final, truth = price_log10, estimate = .pred)$.estimate,
    rsq(ensemble_pred_final, truth = price_log10, estimate = .pred)$.estimate,
    mape(ensemble_pred_final, truth = price_log10, estimate = .pred)$.estimate,
    prop_10
  ), digits = 4)
)

ensemble_log <- ggplot(ensemble_pred_final, aes(x = price_log10, y = .pred)) + 
  geom_abline(lty = 2) + 
  geom_point(alpha = 0.5) + 
  labs(y = "Predicted Price (log 10)", x = "Price (log 10)") +
  coord_obs_pred() +
  theme_minimal() +
  labs(title = "Observed vs predicted values for Price (log 10)")

ggsave(
  filename = here("plots/ensemble_log.png"), 
  plot = ensemble_log,
  width = 6,
  height = 6
)

save(ensemble_metrics_log, file = here("results/ensemble_metrics_log.rda"))

# final model analysis original scale ----
ensemble_pred_final <- ensemble_pred_final %>%
  mutate(
    within_10_percent = abs(pred_price - price) / price <= 0.10
  )

prop_10 <- mean(ensemble_pred_final$within_10_percent)

ensemble_metrics <- tibble(
  Metric = c("RMSE", "MAE", "R²", "MAPE", "Proportion within 10%"),
  Value = c(
    rmse(ensemble_pred_final, truth = price, estimate = pred_price)$.estimate,
    mae(ensemble_pred_final, truth = price, estimate = pred_price)$.estimate,
    rsq(ensemble_pred_final, truth = price, estimate = pred_price)$.estimate,
    mape(ensemble_pred_final, truth = price, estimate = pred_price)$.estimate,
    prop_10
  )
) %>%
  mutate(Value = case_when(
    Metric %in% c("RMSE", "MAE") ~ as.character(round(Value)), 
    TRUE ~ sprintf("%.4f", Value) 
  ))

ensemble_orig <- ggplot(ensemble_pred_final, aes(x = price, y = pred_price)) + 
  geom_abline(lty = 2) + 
  geom_point(alpha = 0.5) + 
  labs(y = "Predicted Price", x = "Price") +
  coord_obs_pred() +
  theme_minimal() +
  labs(title = "Observed vs predicted values for Price")

ggsave(
  filename = here("plots/ensemble_orig.png"), 
  plot = ensemble_orig,
  width = 6,
  height = 6
)

save(ensemble_metrics, file = here("results/ensemble_metrics.rda"))
