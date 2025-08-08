import pandas as pd
from sklearn.impute import KNNImputer
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OrdinalEncoder
import seaborn as sns
import matplotlib.pyplot as plt



def drop_columns_with_missing_values(df: pd.DataFrame, threshold: float = 0.2) -> pd.DataFrame:
    """
    Removes columns from the DataFrame that have more than `threshold` proportion of missing values.

    Parameters:
        df (pd.DataFrame): The input DataFrame.
        threshold (float): The maximum allowed proportion of missing values (default 0.2 for 20%).

    In the middle, it prints a list with the columns that exceed the threshold and were dropped.

    Returns:
        pd.DataFrame: DataFrame with columns dropped if they exceed the missing value threshold.

    """
    missing_fraction = pd.Series(df.isnull().mean(axis=0), index=df.columns)
    cols_to_drop = [col for col, frac in missing_fraction.items() if frac > threshold]
    if cols_to_drop:
        percent = threshold * 100
        print(f"The following columns were dropped because their missing value percentage exceeded the threshold of {percent:.0f}%: {cols_to_drop}")
    else:
        print("No columns exceeded the missing value threshold. No columns were dropped.")
    
    return df.drop(columns=cols_to_drop)

def impute_missing_knn(df: pd.DataFrame, n_neighbors: int = 5) -> pd.DataFrame:
    """
    Esta función toma un dataframe. Extrae las columnas numéricas del mismo, preprocesa dichas columnas
    y las guarda en un dataframe por aparte. Dicho dataframe lo reescala utilizando un StandardScaler.

    Utilizamos el KNN imputer sobre el df escalado. Tomamos los 5 vecinos más cercanos.
    Las columnas imputadas las colocamos en el dataframe original.
    Transformamos a la inversa las columas escaladas para recuperar valores originales.

    Devuelve el dataframe con las columnas imputadas.
    """

    num_cols = df.select_dtypes(include=np.number).columns
    scaler = StandardScaler()
    df_scaled = scaler.fit_transform(df[num_cols])
    df_scaled = pd.DataFrame(df_scaled, columns=num_cols, index=df.index)
    imputer = KNNImputer(n_neighbors=n_neighbors, weights='uniform')
    imputed_data = imputer.fit_transform(df_scaled)
    df[num_cols] = pd.DataFrame(imputed_data, columns=num_cols, index=df.index)
    df[num_cols] = scaler.inverse_transform(df[num_cols])
    print(f'Lista de columnas que fueron imputadas con KNN: {list(num_cols)}')
    return df

def impute_with_mode(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values in each column with the mode (most frequent value).
    This function is specifically designed for categorical columns.
    """
    df_copy = df.copy()
    cat_cols = df_copy.select_dtypes(include=['number', 'object', 'string']).columns
    for col in df_copy.columns:
        if df_copy[col].isnull().sum() > 0:
            df_copy[col] = df_copy[col].fillna(df_copy[col].mode().iloc[0])
    print(f'Lista de columnas que fueron imputadas con la moda: {cat_cols}')
    return df_copy

def impute_with_mean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values in each column with the mean (for numeric columns).
    """
    df_copy = df.copy()
    for col in df_copy.select_dtypes(include=['number']).columns:
        if df_copy[col].isnull().sum() > 0:
            df_copy[col] = df_copy[col].fillna(df_copy[col].mean())
    return df_copy

def impute_with_median(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values in each column with the median (for numeric columns).
    """
    df_copy = df.copy()
    for col in df_copy.select_dtypes(include=['number']).columns:
        if df_copy[col].isnull().sum() > 0:
            df_copy[col] = df_copy[col].fillna(df_copy[col].median())
    return df_copy

def handle_outliers(df: pd.DataFrame, method: str = 'iqr', z_thresh: float = 3.0, iqr_factor: float = 1.5) -> pd.DataFrame:
    """
    Handle outliers in a DataFrame using either the IQR or Z-score method,
    but only for continuous (numeric, non-categorical) columns.

    Parameters:
        df (pd.DataFrame): Input DataFrame.
        method (str): 'iqr' or 'zscore' to select the outlier detection method.
        z_thresh (float): Z-score threshold for outlier detection (used if method='zscore').
        iqr_factor (float): Multiplier for IQR to define outlier bounds (used if method='iqr').

    Returns:
        pd.DataFrame: DataFrame with outliers replaced by NaN in continuous columns.
    """
    df_copy = df.copy()
    # Only handle continuous columns: numeric and with more than a few unique values
    continuous_cols = [
        col for col in df_copy.select_dtypes(include=['number']).columns
        if df_copy[col].nunique() > 10
    ]

    if method == 'iqr':
        for col in continuous_cols:
            Q1 = df_copy[col].quantile(0.25)
            Q3 = df_copy[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - iqr_factor * IQR
            upper_bound = Q3 + iqr_factor * IQR
            outliers = (df_copy[col] < lower_bound) | (df_copy[col] > upper_bound)
            df_copy.loc[outliers, col] = np.nan
    elif method == 'zscore':
        for col in continuous_cols:
            col_mean = df_copy[col].mean()
            col_std = df_copy[col].std()
            if col_std == 0:
                continue
            z_scores = (df_copy[col] - col_mean) / col_std
            outliers = z_scores.abs() > z_thresh
            df_copy.loc[outliers, col] = np.nan
    else:
        raise ValueError("method must be either 'iqr' or 'zscore'")

    return df_copy

def handle_missing_values(
    df: pd.DataFrame,
    impute_method: str = 'knn',
    impute_n_neighbors: int = 5,
    categorical_fill_value: str = 'Unknown'
) -> pd.DataFrame:
    """
    Handle missing values in a DataFrame using the specified imputation method.
    For categorical columns (non-numeric), use the specified fill value (default: 'Unknown').
    For numeric columns with 10 or fewer unique values, use the median for imputation.
    For other numeric columns, use the specified imputer.

    Parameters:
        df (pd.DataFrame): Input DataFrame.
        impute_method (str): Imputation method ('knn', 'mean', 'median', etc.).
        impute_n_neighbors (int): Number of neighbors for KNN imputer (if used).
        categorical_fill_value (str): Value to use for imputing categorical variables.

    Returns:
        pd.DataFrame: DataFrame with imputed missing values.
    """
    
    # Only process columns with missing values
    cols_with_missing = df.columns[df.isnull().any()]
    if len(cols_with_missing) == 0:
        return df  # No missing values to handle

    # Restrict further processing to only columns with missing values
    df_copy = df.copy()[cols_with_missing]
    # Separate categorical and numeric columns
    categorical_cols = df_copy.select_dtypes(exclude=['number']).columns
    numeric_cols = df_copy.select_dtypes(include=['number']).columns
    
    # Handle categorical columns
    for col in categorical_cols:
        if df_copy[col].isnull().sum() > 0:
            df_copy[col] = df_copy[col].fillna(categorical_fill_value)
    
    # Handle numeric columns
    if len(numeric_cols) > 0:
        # Identify numeric columns with 10 or fewer unique values (including NaN)
        few_unique_numeric = [col for col in numeric_cols if df_copy[col].nunique(dropna=True) <= 10]
        other_numeric = [col for col in numeric_cols if col not in few_unique_numeric]

        # Impute numeric columns with few unique values using median
        for col in few_unique_numeric:
            if df_copy[col].isnull().sum() > 0:
                df_copy[col] = df_copy[col].fillna(df_copy[col].median())

        # Impute other numeric columns using the specified method
        if other_numeric:
            df_numeric = pd.DataFrame(df_copy[other_numeric])
            if impute_method == 'knn':
                df_numeric_imputed = impute_missing_knn(df_numeric, n_neighbors=impute_n_neighbors)
            elif impute_method == 'mean':
                df_numeric_imputed = impute_with_mean(df_numeric)
            elif impute_method == 'median':
                df_numeric_imputed = impute_with_median(df_numeric)
            elif impute_method == 'mode':
                df_numeric_imputed = impute_with_mode(df_numeric)
            else:
                raise ValueError(f"Unknown imputation method: {impute_method}")
            df_copy[other_numeric] = df_numeric_imputed
    
    # Print summary of imputation
    if len(categorical_cols) > 0:
        print(f'Categorical columns imputed with "{categorical_fill_value}": {list(categorical_cols)}')
        # Replace the imputed categorical columns in the original DataFrame with the imputed values from df_copy
        df[cols_with_missing] = df_copy[categorical_cols]
    if len(numeric_cols) > 0:
        print(f'Numeric columns processed with {impute_method}: {list(numeric_cols)}')
        # Replace the imputed numeric columns in the original DataFrame with the imputed values from df_copy
        df[numeric_cols] = df_copy[numeric_cols]

    return df

def preprocess_dataframe(
    df: pd.DataFrame,
    handle_outliers_method: str = 'iqr',
    z_thresh: float = 3.0,
    iqr_factor: float = 1.5,
    impute_n_neighbors: int = 5,
    impute_method: str = 'knn'
) -> pd.DataFrame:
    """
    Process a DataFrame by handling outliers and imputing missing values.

    Parameters:
        df (pd.DataFrame): Input DataFrame.
        handle_outliers_method (str): 'iqr' or 'zscore' for outlier detection.
        z_thresh (float): Z-score threshold for outlier detection.
        iqr_factor (float): IQR multiplier for outlier detection.
        impute_n_neighbors (int): Number of neighbors for KNN imputer.
        impute_method (str): Imputation method ('knn', 'mean', 'median', etc.).

    Returns:
        pd.DataFrame: Processed DataFrame.
    """

    # Impute missing values using the new handler. Only for numerical values.
    df_processed = handle_missing_values(
        df_processed,
        impute_method=impute_method,
        impute_n_neighbors=impute_n_neighbors
    )

    # Handle outliers
    df_processed = handle_outliers(
        df,
        method=handle_outliers_method,
        z_thresh=z_thresh,
        iqr_factor=iqr_factor
    )

    df_copy = df_processed.copy()
    cat_cols = df_copy.select_dtypes(exclude=['number']).columns
    for col in df_copy.columns:
      if df_copy[col].isnull().sum() > 0:
          df_copy[col] = df_copy[col].fillna(df_copy[col].mode().iloc[0])
    print(f'Lista de columnas que fueron imputadas con la moda: {list(cat_cols)}')
    df_processed = df_copy

    return df_processed


def detect_rare_categories(df, col, threshold=0.01):
    """
    # Detects rare categories in a specified column of a DataFrame.
    # Args:
    #   df (pd.DataFrame): The DataFrame to analyze.
    #   col (str): The column name to check for rare categories.
    #   threshold (float): The frequency threshold below which a category is considered rare (default 0.01).
    # Returns:
    #   list: A list of categories in 'col' whose relative frequency is less than 'threshold'.
    """
    freq = df[col].value_counts(normalize=True)
    rare_cats = freq[freq < threshold].index.tolist()
    return rare_cats

# Example usage
#rare_cuisines = detect_rare_categories(df, 'cuisine_type')

def handle_rare_categories(df, column, threshold=0.01):
    """
    Replace rare categories in a column with 'Other' based on frequency threshold.
    """
    freq = df[column].value_counts(normalize=True)
    rare = freq[freq < threshold].index
    df[column] = df[column].apply(lambda x: 'Other' if x in rare else x)


def encode_ordinal_columns(df, ordinal_cols):
    """
    Applies ordinal encoding to the specified ordinal categorical columns in the DataFrame.

    Args:
        df (pd.DataFrame): The input DataFrame.
        ordinal_cols (list): List of column names to encode.

    Returns:
        pd.DataFrame: DataFrame with ordinal columns encoded.
    """
    encoder = OrdinalEncoder()
    df[ordinal_cols] = encoder.fit_transform(df[ordinal_cols])
    return df

def scale_features(X):
    """
    Scales the features of X using StandardScaler.

    Args:
        X (pd.DataFrame or np.ndarray): The input features to scale.

    Returns:
        np.ndarray: The scaled features.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled
