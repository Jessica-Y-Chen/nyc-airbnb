# Final Project ----
# Setup pre-processing/recipes

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)

# handle common conflicts
tidymodels_prefer()

# load objects
load(here("data/airbnb_train.rda"))

# build null recipe ----
airbnb_recipe_null <- recipe(
  price_log10 ~ .,
  data = airbnb_train
) %>%
  step_rm(price, last_review, name, host_name, id, host_id) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_impute_mode(all_nominal_predictors()) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_zv(all_predictors()) %>%
  step_normalize(all_numeric_predictors())

# check recipe
airbnb_recipe_null %>%
  prep() %>%
  bake(new_data = NULL) %>%
  head()

# build lm recipe ----
airbnb_recipe_lm <- recipe(
  price_log10 ~ .,
  data = airbnb_train
) %>%
  step_rm(price, last_review, name, host_name, id) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_impute_mode(all_nominal_predictors()) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_interact(~ reviews_per_month:availability_365) %>%
  step_interact(~ reviews_per_month:number_of_reviews) %>%
  step_zv(all_predictors()) %>%
  step_normalize(all_predictors()) 

# check recipe
airbnb_recipe_lm %>%
  prep() %>%
  bake(new_data = NULL) %>%
  view()


# build bt recipe ----
airbnb_recipe_bt <- recipe(
  price_log10 ~ .,
  data = airbnb_train
) %>%
  step_rm(price, last_review, name, host_name, id) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_impute_mode(all_nominal_predictors()) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_interact(~ reviews_per_month:availability_365) %>%
  step_interact(~ reviews_per_month:number_of_reviews) %>%
  step_zv(all_predictors())

# check recipe
airbnb_recipe_bt %>%
  prep() %>%
  bake(new_data = NULL) %>%
  view()

#bt recipe improved ---- 
airbnb_recipe_bt2 <- recipe(
  price_log10 ~ .,
  data = airbnb_train
) %>%
  step_rm(price, last_review, name, host_name, id) %>%
  step_unknown(all_nominal_predictors()) %>%
  step_novel(all_nominal_predictors()) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_impute_mode(all_nominal_predictors()) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_interact(~ reviews_per_month:availability_365) %>%
  step_interact(~ reviews_per_month:number_of_reviews) %>%
  step_zv(all_predictors())

# check recipe
airbnb_recipe_bt2 %>%
  prep() %>%
  bake(new_data = NULL) %>%
  view()


# build mars recipe ----
airbnb_recipe_mars <- recipe(
  price_log10 ~ .,
  data = airbnb_train
) %>%
  step_rm(price, last_review, name, host_name, id) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_impute_mode(all_nominal_predictors()) %>%
  step_zv(all_predictors())

# check recipe
airbnb_recipe_mars %>%
  prep() %>%
  bake(new_data = NULL) %>%
  glimpse()

# build svm recipe ----
airbnb_recipe_svm <- recipe(
  price_log10 ~ .,
  data = airbnb_train
) %>%
  step_rm(price, last_review, name, host_name, id) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_impute_mode(all_nominal_predictors()) %>%
  step_other(all_nominal_predictors(), threshold = 0.01) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_zv(all_predictors()) %>%
  step_normalize(all_predictors()) 

# check recipe
airbnb_recipe_svm %>%
  prep() %>%
  bake(new_data = NULL) %>%
  glimpse()

# build nn recipe ----
airbnb_recipe_nn <- recipe(
  price_log10 ~ ., 
  data = airbnb_train
) %>%
  step_rm(price, last_review, name, host_name, id) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_impute_mode(all_nominal_predictors()) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_interact(~ reviews_per_month:availability_365) %>%
  step_interact(~ reviews_per_month:number_of_reviews) %>%
  step_zv(all_predictors()) %>%
  step_normalize(all_numeric_predictors())   # ✅ NEW: Normalize numeric inputs

# check recipe
airbnb_recipe_nn %>%
  prep() %>%
  bake(new_data = NULL) %>%
  glimpse()

# build rf recipe ----
airbnb_recipe_rf <- recipe(
  price_log10 ~ .,
  data = airbnb_train
) %>%
  step_rm(price, last_review, name, host_name, id) %>%         
  step_impute_median(all_numeric_predictors()) %>%              
  step_impute_mode(all_nominal_predictors()) %>%               
  step_other(all_nominal_predictors()) %>%                      
  step_dummy(all_nominal_predictors()) %>%                     
  step_zv(all_predictors())

# check recipe
airbnb_recipe_rf %>%
  prep() %>%
  bake(new_data = NULL) %>%
  view()

# rf recipe improved
airbnb_recipe_rf2 <- recipe(
  price_log10 ~ .,
  data = airbnb_train
) %>%
  step_rm(price, last_review, name, host_name, id) %>%
  step_unknown(all_nominal_predictors()) %>%
  step_novel(all_nominal_predictors()) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_impute_mode(all_nominal_predictors()) %>%
  step_other(all_nominal_predictors(), threshold = 0.01) %>%
  step_dummy(all_nominal_predictors()) %>%
#  step_interact(~ reviews_per_month:availability_365) %>% # remove step_interact per prof kuyper
#  step_interact(~ reviews_per_month:number_of_reviews) %>% # remove step_interact per prof kuyper
  step_corr(all_numeric_predictors(), threshold = 0.9) %>%
  step_zv(all_predictors())


airbnb_recipe_rf2 %>%
  prep() %>%
  bake(new_data = NULL) %>%
  view()

# build knn recipe ----
airbnb_recipe_knn <- recipe(
  price_log10 ~ ., 
  data = airbnb_train
) %>%
  step_rm(price, last_review, name, host_name, id) %>%
  step_impute_median(all_numeric_predictors()) %>%              
  step_impute_mode(all_nominal_predictors()) %>%
  step_other(all_nominal_predictors()) %>% 
  step_dummy(all_nominal_predictors()) %>%
  step_zv(all_predictors()) %>%
  step_normalize(all_predictors())

# check recipe
airbnb_recipe_knn %>% 
  prep() %>% 
  bake(new_data = NULL)|>
  glimpse()

# save/write out recipe ----
save(airbnb_recipe_null, file = here("recipes/airbnb_recipe_null.rda"))
save(airbnb_recipe_lm, file = here("recipes/airbnb_recipe_lm.rda"))
save(airbnb_recipe_bt, file = here("recipes/airbnb_recipe_bt.rda"))
save(airbnb_recipe_bt2, file = here("recipes/airbnb_recipe_bt2.rda"))
save(airbnb_recipe_mars, file = here("recipes/airbnb_recipe_mars.rda"))
save(airbnb_recipe_svm, file = here("recipes/airbnb_recipe_svm.rda"))
save(airbnb_recipe_nn, file = here("recipes/airbnb_recipe_nn.rda"))
save(airbnb_recipe_rf, file = here("recipes/airbnb_recipe_rf.rda"))
save(airbnb_recipe_rf2, file = here("recipes/airbnb_recipe_rf2.rda"))
save(airbnb_recipe_knn, file = here("recipes/airbnb_recipe_knn.rda"))