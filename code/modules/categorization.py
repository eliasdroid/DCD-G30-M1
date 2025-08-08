import pandas as pd
import numpy as np


def check_data_completeness(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a DataFrame with:
        - nan_values: Number of NaN values per column
        - completeness_score: Proportion of non-missing values for each column (0 to 1)
        - data_types: Data types of each column
    And concatenates this with the df.describe() output.
    """
    # Calculate metrics for each column
    nan_values = df.isna().sum()
    completeness_score = df.notna().mean()  # Proportion of non-missing values per column
    data_types = df.dtypes

    # Create summary DataFrame
    summary_df = pd.DataFrame({
        'Valores NaN': nan_values,
        'Completeness_score': completeness_score,
        'Tipo de datos': data_types
    }).T  # Transpose to have metrics as rows and columns as columns

    # Get describe output
    describe_df = df.describe(include='all')

    # Concatenate both DataFrames
    result_df = pd.concat([summary_df, describe_df])

    return result_df


def convert_string_missing_to_nan(df: pd.DataFrame, missing_strings: list = None) -> pd.DataFrame:
    """
    Converts string representations of missing values to actual NaN values.

    Args:
        df: DataFrame to process
        missing_strings: List of strings to convert to NaN.
                        Default: ['', 'nan', 'NaN', 'NULL', 'null', 'None', 'none','?']

    Returns:
        DataFrame with string missing values converted to NaN
    """
    if missing_strings is None:
        missing_strings = ['', 'nan', 'NaN', 'NULL', 'null', 'None', 'none','?']

    df_copy = df.copy()

    # Process only object (string) columns
    object_columns = df_copy.select_dtypes(include=['object']).columns

    for col in object_columns:
        # Convert to string first to handle any non-string values
        df_copy[col] = df_copy[col].astype(str)

        # Replace missing string values with NaN
        for missing_str in missing_strings:
            df_copy[col] = df_copy[col].replace(missing_str, np.nan)
            

        # Also replace 'nan' (case insensitive)
        df_copy[col] = df_copy[col].replace('nan', np.nan)
        df_copy[col] = df_copy[col].replace('null', np.nan)
        df_copy[col] = df_copy[col].replace('none', np.nan)


    return df_copy


def detect_all_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detects all types of missing values in a DataFrame, not just NaN.
    Handles: NaN, None, empty strings, "NaN", "null", "NULL", etc.
    
    Args:
        df: DataFrame to analyze
        
    Returns:
        DataFrame with missing value counts for each column (only columns with missing values > 0)
    """
    missing_summary = {}
    
    for col in df.columns:
        # Standard NaN detection
        nan_count = df[col].isna().sum()
        
        
        # Additional missing value patterns
        if df[col].dtype == 'object':
            # For object columns, check for string representations of missing values
            empty_strings = (df[col] == '').sum()
            nan_strings = (df[col].astype(str).str.lower() == 'nan').sum()
            null_strings = (df[col].astype(str).str.lower() == 'null').sum()
            none_values = (df[col] == None).sum()
            question_strings = (df[col] == '?').sum()
            
            total_missing = nan_count + empty_strings + nan_strings + null_strings + none_values + question_strings
        else:
            total_missing = nan_count
            
        # Only include columns with missing values > 0
        if total_missing > 0:
            missing_summary[col] = {
                'Column' : col,
                'NaN_Count': nan_count,
                'Total_Missing': total_missing,
                'Missing_Percentage': (total_missing / len(df)) * 100,
                'Data_Type': df[col].dtype
            }
    
    return pd.DataFrame(missing_summary)


def classify_columns_continuous_categorical(df: pd.DataFrame, threshold: int = 10) -> dict:
    """
    Classifies columns as 'continuous' or 'categorical'.
    - Numeric columns with unique values > threshold are 'continuous', else 'categorical'.
    - Non-numeric columns are 'categorical'.
    Args:
        df: DataFrame to classify
        threshold: unique value cutoff for numeric columns
    Returns:
        dict: {column_name: 'continuous' or 'categorical'}
    """
    classification = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            n_unique = df[col].nunique(dropna=True)
            if (n_unique > threshold) & (df[col].dtype in [np.float64, np.int64]):
                classification[col] = 'Continua'
            else:
                classification[col] = 'Discreta'
        else:
            classification[col] = 'Discreta'
    return classification

def get_missing_data(df: pd.DataFrame):
    """
    Get a statical missing values from a data set.

    Parameters:
        df (pd.DataFrame): The input DataFrame.

    Returns:
        pd.DataFrame: DataFrame with the statical missing values
    """
    total = df.isnull().sum()
    percent = (df.isnull().sum()/df.isnull().count()*100)
    tt = pd.concat([total, percent], axis=1, keys=['Total', 'Percent'])
    types = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        types.append(dtype)
    tt['Types'] = types
    return(np.transpose(tt))

    
def most_frequent_values(data):

    """
    Calculates the most frequent value (mode) for each column in the DataFrame, along with its frequency and percentage of total non-missing values.
    
    Parameters:
        data (pd.DataFrame): The input DataFrame.
    
        Returns:
            pd.DataFrame: Transposed DataFrame containing, for each column:
                - Total: Number of non-missing values
                - Most frequent item: The most common value in the column
                - Frequence: The count of the most common value
                - Percent from total: Percentage of the most common value among non-missing values
    """

    total = data.count()
    tt = pd.DataFrame(total)
    tt.columns = ['Total']
    items = []
    vals = []
    for col in data.columns:
        try:
            itm = data[col].value_counts().index[0]
            val = data[col].value_counts().values[0]
            items.append(itm)
            vals.append(val)
        except Exception as ex:
            print(ex)
            items.append(0)
            vals.append(0)
            continue
    tt['Most frequent item'] = items
    tt['Frequence'] = vals
    tt['Percent from total'] = np.round(vals / total * 100, 3)
    return(np.transpose(tt))

def unique_values(data):
    """
    Calculates the number of unique values for each column in the DataFrame.

    Parameters:
        data (pd.DataFrame): The input DataFrame.

    Returns:
        pd.DataFrame: Transposed DataFrame containing, for each column:
            - Total: Number of non-missing values
            - Uniques: Number of unique values in the column
    """
    total = data.count()
    tt = pd.DataFrame(total)
    tt.columns = ['Total']
    uniques = []
    for col in data.columns:
        unique = data[col].nunique()
        uniques.append(unique)
    tt['Uniques'] = uniques
    return(np.transpose(tt))

def columns_with_missing_values(data):
    """
    Returns a DataFrame with columns that have missing values, along with their data types.

    Parameters:
        data (pd.DataFrame): The input DataFrame.

    Returns:
        pd.DataFrame: DataFrame with columns 'Column' and 'Type' for columns with missing values.
    """
    missing_cols = data.columns[data.isnull().any()]
    types = [data[col].dtype for col in missing_cols]
    return pd.DataFrame({'Column': missing_cols, 'Type': types}).reset_index(drop=True)