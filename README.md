# Model Failure Early-Warning for Deployed Machine Learning Systems

## Overview
This project investigates whether model-health signals and data-distribution changes can provide early indications of performance degradation in deployed machine learning systems.

## Monitoring Signals
- Prediction confidence
- Prediction entropy
- Feature-level distribution drift
- Prediction-distribution shift

## Datasets
- LAMDA
- BODMAS
- EMBER2018

## Machine Learning Models
- Random Forest
- Logistic Regression
- XGBoost
- LightGBM

## Project Structure
- `src/`: Python implementation and analysis scripts
- `results/`: Experimental results, CSV files and visualizations

## Objective
Evaluate whether monitoring signals are associated with subsequent changes in model Recall and F1-score.

## Limitations
This is an experimental monitoring prototype. Warning quality and false alarms depend on the dataset and model; reliable failure prediction is not guaranteed.
