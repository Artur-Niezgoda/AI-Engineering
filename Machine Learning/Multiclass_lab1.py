import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsOneClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.base import BaseEstimator
from typing import Any, Tuple

import warnings
warnings.filterwarnings('ignore')


import pandas as pd

def load_data(eda=False) -> pd.DataFrame:
    """Loads the "Estimation of Obesity Levels" dataset from a hardcoded URL.

    Returns:
        pandas.DataFrame: The raw obesity dataset.
        (Data dictionary docstring would go here...)
    """
    file_path = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/GkDzb7bWrtvGXdPOfk6CIg/Obesity-level-prediction-dataset.csv"
    data = pd.read_csv(file_path)
    print("--- Data Loaded Successfully ---")

    if eda==True:

        perform_initial_eda(data)

    return data

def perform_initial_eda(data: pd.DataFrame) -> None:
    """Prints and plots an initial exploratory analysis of the dataframe.

    Args:
        data (pd.DataFrame): The raw, combined DataFrame as loaded.
    """
    
    print("\n--- First 5 Rows ---")
    print(data.head())
    print("----------------------")

    print("\n--- Dataset Info ---")
    data.info()
    print("--------------------")

    print("\n--- Null Value Check ---")
    print(data.isnull().sum())
    print("------------------------")

    print("\n--- Numerical Summary ---")
    print(data.describe())
    print("-------------------------")

    print("\n--- Plotting Target Distribution ---")
    # Distribution of target variable
    plt.figure(figsize=(10, 6))
    sns.countplot(y='NObeyesdad', data=data, order = data['NObeyesdad'].value_counts().index)
    plt.title('Distribution of Obesity Levels')
    plt.show()
    print("------------------------------------")


def data_preprocessing(data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Preprocesses the obesity dataset for machine learning.

    This function performs three main operations:
    1. Scales all continuous numerical features using StandardScaler.
    2. One-hot encodes all categorical features (dropping the first category).
    3. Label-encodes the target variable 'NObeyesdad'.

    Args:
        data (pd.DataFrame): The raw, combined DataFrame as loaded.

    Returns:
        Tuple[pd.DataFrame, pd.Series]: 
            - X (pd.DataFrame): The fully preprocessed feature matrix.
            - y (pd.Series): The encoded target variable.
    """
    
    # --- 1. Standardize Continuous Features ---
    
    # Identify continuous columns (any float type)
    continuous_columns = data.select_dtypes(include=['float64']).columns.tolist()

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(data[continuous_columns])

    # Convert back to a DataFrame with original column names
    scaled_df = pd.DataFrame(
        scaled_features, 
        columns=scaler.get_feature_names_out(continuous_columns)
    )

    # Combine scaled continuous features with the rest of the data
    # Note: We drop the *original* unscaled continuous columns
    scaled_data = pd.concat(
        [data.drop(columns=continuous_columns), scaled_df], 
        axis=1
    )

    # --- 2. One-Hot Encode Categorical Features ---
    
    # Identify categorical columns (any object type)
    categorical_columns = scaled_data.select_dtypes(include=['object']).columns.tolist()
    
    # Ensure the target variable is not in the feature list
    if 'NObeyesdad' in categorical_columns:
        categorical_columns.remove('NObeyesdad')

    encoder = OneHotEncoder(sparse_output=False, drop='first')
    encoded_features = encoder.fit_transform(scaled_data[categorical_columns])

    # Convert to a DataFrame with new feature names
    encoded_df = pd.DataFrame(
        encoded_features, 
        columns=encoder.get_feature_names_out(categorical_columns)
    )

    # Combine encoded categorical features with the rest of the data
    # Note: We drop the *original* unencoded categorical columns
    prepped_data = pd.concat(
        [scaled_data.drop(columns=categorical_columns), encoded_df], 
        axis=1
    )

    # --- 3. Encode Target Variable ---
    
    # Use 'category' dtype's built-in codes for simple label encoding
    prepped_data['NObeyesdad'] = prepped_data['NObeyesdad'].astype('category').cat.codes

    # --- 4. Prepare Final X and y ---
    
    X = prepped_data.drop('NObeyesdad', axis=1)
    y = prepped_data['NObeyesdad']
    
    return X, y


def evaluate_model(x_train: Any, y_train: Any, 
                   x_test: Any, y_test: Any, 
                   strategy: str = 'ova') -> Tuple[BaseEstimator, float]:
    """
    Trains and evaluates a multi-class Logistic Regression model.

    This function can train using either the 'ova' (One-vs-All) or
    'ovo' (One-vs-One) strategy. It fits the model, evaluates it on
    the test set, and returns both the trained model and the
    accuracy score.

    Args:
        x_train (array-like): The training feature matrix.
        y_train (array-like): The training target vector.
        x_test (array-like): The testing feature matrix.
        y_test (array-like): The testing target vector.
        strategy (str, optional): The multi-class strategy. 
                                  Must be 'ova' or 'ovo'. Defaults to 'ova'.

    Returns:
        Tuple[BaseEstimator, float]:
            - model (BaseEstimator): The trained scikit-learn model object.
            - accuracy (float): The accuracy score on the test data.
    
    Raises:
        ValueError: If the `strategy` is not 'ova' or 'ovo'.
    """
    if strategy == 'ova':
        model = LogisticRegression(multi_class='ovr', max_iter=1000)
    elif strategy == 'ovo':
        model = OneVsOneClassifier(LogisticRegression(max_iter=1000))
    else:
        raise ValueError("Strategy must be 'ova' or 'ovo'")
    
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    return model, accuracy


def generate_model_reports(model: BaseEstimator, 
                             model_name: str,
                             x_test: Any, 
                             y_test: Any, 
                             class_names: list):
    """
    Generates a full classification report and a confusion matrix plot.
    """
    # Get predictions
    y_pred = model.predict(x_test)
    
    # --- 1. Classification Report ---
    print(f"--- Classification Report for {model_name} ---")
    report = classification_report(y_test, y_pred, target_names=class_names)
    print(report)
    
    # --- 2. Confusion Matrix ---
    print(f"\n--- Confusion Matrix for {model_name} ---")
    cm = confusion_matrix(y_test, y_pred)
    
    # Plotting with Seaborn
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, 
                annot=True, 
                fmt='d', 
                cmap='Blues', 
                xticklabels=class_names, 
                yticklabels=class_names)
    plt.title(f'Confusion Matrix: {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()


if __name__ == "__main__":

    raw_df = load_data(True)
    X, y = data_preprocessing(raw_df)

    # Splitting data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Training
    print("--- Strategy: One-vs-All (OvA) ---")
    model_ova, score_ova = evaluate_model(X_train, y_train, X_test, y_test, strategy='ova')
    print(f"Test Accuracy: {score_ova:.2%}")
    
    print("\n--- Strategy: One-vs-One (OvO) ---")
    model_ovo, score_ovo = evaluate_model(X_train, y_train, X_test, y_test, strategy='ovo')
    print(f"Test Accuracy: {score_ovo:.2%}")


    y_processed = raw_df['NObeyesdad'].astype('category')
    class_names = y_processed.cat.categories.to_list() 

    print(f"Found class names: {class_names}")
    
    generate_model_reports(model_ova, "Logistic Regression (OvA)", X_test, y_test, class_names)
    generate_model_reports(model_ovo, "Logistic Regression (OvO)", X_test, y_test, class_names)