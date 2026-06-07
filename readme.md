# Titanic Survival Prediction Project

This project builds and compares multiple machine learning classification models to predict whether a passenger survived the Titanic disaster. The complete implementation is available in `CompleteMLP1.ipynb`.

## Project Gist

The notebook uses the Titanic dataset loaded directly from Seaborn. It performs data cleaning, handles missing values, prepares the dataset for machine learning, applies train-test splitting, scales features where required, trains multiple classification algorithms, and compares their performance using common classification metrics.

## Workflow

1. Imported the required Python libraries.
2. Loaded the Titanic dataset using `sns.load_dataset("titanic")`.
3. Selected useful features for prediction.
4. Cleaned missing values:
   - Filled `age` using the median.
   - Filled `fare` using the median.
   - Filled `embarked` using the mode.
5. Converted categorical columns into numeric form using one-hot encoding.
6. Split the data into training and testing sets.
7. Applied `StandardScaler` for models that benefit from scaled features.
8. Trained and evaluated all models.
9. Stored every model result one by one in a `results` list and `results_df` DataFrame.

## Models Used

- Logistic Regression
- K-Nearest Neighbors
- Gaussian Naive Bayes
- Support Vector Machine
- Decision Tree
- Random Forest
- AdaBoost
- Gradient Boosting
- XGBoost
- Stacking Classifier

## Evaluation Metrics

Each model is evaluated using:

- Model Name
- Training Accuracy
- Testing Accuracy
- Precision
- Recall
- F1 Score

The final comparison is stored in `results_df`, which sorts and displays the model performance for easy comparison.

## Files

- `CompleteMLP1.ipynb`: Main notebook containing the full Titanic classification project.
- `readme.md`: Summary of the project.

## How to Run

Open `CompleteMLP1.ipynb` using the configured `tfenv` kernel and run the notebook cells from top to bottom.
