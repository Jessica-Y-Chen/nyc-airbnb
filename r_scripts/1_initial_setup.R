# Final Project ----
# Initial data checks, data splitting, & data folding

# load packages ----
library(tidyverse)
library(tidymodels)
library(patchwork)
library(here)
library(knitr)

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
) |>
  kable()

tibble(Variable = names(sapply(airbnb_data, function(x) sum(is.na(x)))), `Missing Count` = sapply(airbnb_data, function(x) sum(is.na(x)))) %>% 
  filter(`Missing Count` > 0) |>
  kable()

# target variable eda ----
airbnb_data |>
  select(price) |>
  skimr::skim_without_charts() |>
  kable()

# check distribution
# density plot
p1 <- ggplot(airbnb_data, aes(price)) +
  geom_density() + 
  geom_rug(alpha = 0.1) +
  theme_minimal() +
  theme(
    axis.text.y = element_blank(),
    axis.title.y = element_blank(),
  )

# boxplot
p2 <- ggplot(airbnb_data, aes(price)) +
  geom_boxplot() + 
  theme_void()

# boxplot over density plot
graphic_1 <- p2 / p1 + 
  plot_layout(heights = unit(c("1", "5"), units = "cm"))

graphic_1

ggsave(
  filename = here("plots/initial_distribution.png"),
  plot = graphic_1,
  width = 5,
  height = 3.5
)

# on log10 scale
p1 <- ggplot(airbnb_data, aes(price)) +
  geom_density() + 
  geom_rug(alpha = 0.1) +
  scale_x_log10() +
  xlab("log 10 of price") + 
  theme_minimal() +
  theme(
    axis.text.y = element_blank(),
    axis.title.y = element_blank()
  )

p2 <- ggplot(airbnb_data, aes(price)) +
  geom_boxplot() + 
  scale_x_log10() +
  theme_void()

graphic_2 <- p2 / p1 + 
  plot_layout(heights = unit(c("1", "5"), units = "cm"))

graphic_2

ggsave(
  filename = here("plots/log10_distribution.png"),
  plot = graphic_2,
  width = 5,
  height = 3.5
)

# add transformed target variable

airbnb_data <- airbnb_data |>
  filter(price > 0) |>
  mutate(
    price_log10 = log10(price),
    days_since_last_review = if_else(
      is.na(last_review),
      NA_integer_,
      as.integer(Sys.Date() - last_review)
    )
  )

# splitting & folds ----
airbnb_split <- initial_split(airbnb_data, prop = 0.75, strata = price_log10)

airbnb_train <- training(airbnb_split)
airbnb_test <- testing(airbnb_split)

# resamples: v-fold
airbnb_folds <- airbnb_train |>
  vfold_cv(v = 5, repeats = 3, strata = price_log10)

# save/write out
save(airbnb_data, file = here("data/airbnb_data.rda"))
save(airbnb_train, file = here("data/airbnb_train.rda"))
save(airbnb_test, file = here("data/airbnb_test.rda"))
save(airbnb_folds, file = here("data/airbnb_folds.rda"))

