## R scripts

This folder contains all R scripts used for the Grainssan Final Project, in chronological order

- `1_initial_setup.R`: Split data into testing and training, cleaned data, cv folds
 
- `2_recipes.R`: Setup pre-processing/recipes

- `fit_null.R`: Fits a null model for baseline comparison

- `fit_lm.R`: Fits a linear regression model

- `tune_bt.R` + `tune_bt_refined.R`: Tunes boosted tree models (initial and refined)

- `tune_knn.R`: Tunes k-nearest neighbors model

- `tune_mars.R`: Tunes multivariate adaptive regression splines model

- `tune_nn.R`: Tunes neural network model

- `tune_rf.R`+ `tune_rf_refined.R`: Tunes random forest models (initial and refined)

- `tune_svm_poly.R`: Tunes polynomial support vector machine model

- `ensemble.R`: Combines multiple models into an ensemble

- `ensemble_refined.R`: Refines the ensemble model (boosted tree and random forest)

- `model_analysis.R`: Compares model performance and visualizes results in table

- `final_model_analysis.R`: Final evaluation and interpretation of the selected model