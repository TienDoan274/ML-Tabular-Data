This repository is a collection of exercises and mini‑projects from several courses, all centered around **data analysis and machine learning on tabular data**.  
Below is a summary of the main knowledge and skills learned in each courset.

### 1. Machine Learning

- **Data preprocessing and cleaning**: Rename and standardize columns, safely parse JSON `judgement` fields, handle missing values and invalid records, and convert timestamps into usable datetime features.  
- **Exploratory data analysis (EDA)**: Analyze distributions of submissions per student, average and maximum scores, lateness coefficients, error types, and problem difficulty; visualize learning curves, timelines, and activity heatmaps by hour and day of week.  
- **Feature engineering**: Build rich per‑student features, such as counts of different error types, number of successful/failed submissions, score bands, average solve time, and per‑problem mean scores and coefficients.  
- **Score prediction models**: Formulate regression tasks for different score types (quiz, lab, final exam, etc.), train LightGBM models with K‑fold cross‑validation, and evaluate performance using RMSE.  
- **Model scaling and variants**: Compare models trained on raw features vs. scaled features (e.g., MinMaxScaler), and study how scaling impacts training stability and error.  
- **Advanced tuning and ensembles**: Use Optuna to tune hyperparameters for LightGBM, XGBoost, and CatBoost, then combine them into weighted ensembles to improve prediction accuracy and robustness.  
- **Submission and deployment logic**: Generate predictions for students without known scores, clip predictions to valid score ranges, and export submission files in the required format (CSV).  

### 2. Python Programming for Machine Learning



- **1. Data Preprocessing**: Clean and prepare tabular datasets (handle missing values/outliers, encode categories, scale features) and split data into training and test sets.  
- **2. Univariate Analysis**: Understand individual features through basic statistics and simple visualizations, and see how single variables relate to the target.  
- **3. Multivariate Analysis**: Explore relationships between multiple features, study correlations, and get intuition about interactions and redundant information.  
- **4. Classification Models and Evaluation Methods**: Build basic classification models and learn to read and compare evaluation metrics such as accuracy, precision/recall, F1‑score, and confusion matrices.  
- **5. Feature Selection**: Practice selecting useful features and reducing noise to make models simpler and more generalizable.  
- **6. Regression Models and Evaluation Methods**: Train regression models for continuous targets and interpret error metrics (MSE, RMSE, MAE, \(R^2\)) to judge model quality.  
- **7. Boosting and Ensemble Methods**: Experience how combining many weak learners (boosting, bagging, random forests, gradient boosting) can improve performance on tabular problems.  
- **8. Model Selection**: Use cross‑validation and simple hyperparameter search to pick a good model and balance underfitting vs. overfitting.  
- **Course report**: Reflect on the end‑to‑end workflow: from raw data to a trained, evaluated model on tabular datasets.  

### 3. Math for Computer Science

The `Math for Computer Science` folder connects mathematical concepts with data analysis and machine learning through practical notebooks.

- **Exploratory Data Analysis**: Use basic statistics and plots to understand datasets and practice thinking about data from a mathematical point of view.  
- **Regression on Boston Housing**: Build simple regression models on the Boston Housing dataset and connect model outputs to real‑world variables (e.g., house prices).  
- **Bias‑Variance Tradeoff**: Change model complexity to see underfitting and overfitting in practice, and relate this behavior to the bias‑variance tradeoff.  
- **Math foundations for ML**: Strengthen intuition for functions, vectors, and basic probability/statistics as the mathematical backbone of machine learning.  
- **Course report**: Summarize how mathematical ideas appear in practical ML tasks and what was learned from the notebooks.  

Overall, this repository captures a learning path from **basic data preprocessing and analysis**, through **classical machine learning models on tabular data**, to **more advanced topics like hyperparameter tuning and ensembles**, grounded in both programming practice and mathematical understanding.
