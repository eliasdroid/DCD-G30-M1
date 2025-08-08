from sklearn.decomposition import PCA
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_selection import SelectKBest, f_classif
import pandas as pd
import numpy as np

def add_most_preferent_cuisine_column(restaurants_df, cuisine_df, users_cuisine_df):
    """
    Adds a column to restaurants_df with the most preferred type of food (Rcuisine) for users,
    based on users' preferences and the types of food offered by each restaurant.

    Parameters:
        restaurants_df (pd.DataFrame): DataFrame with restaurant info, must have 'placeID'.
        cuisine_df (pd.DataFrame): DataFrame with columns ['placeID', 'Rcuisine'].
        users_cuisine_df (pd.DataFrame): DataFrame with columns ['userID', 'Rcuisine'].

    Returns:
        pd.DataFrame: restaurants_df with a new column 'most_preferent_Rcuisine'.
    """
    # Step 1: For each restaurant, get all its Rcuisine(s)
    # Step 2: For each Rcuisine, count how many users prefer it (from users_cuisine_df)
    # Step 3: For each restaurant, select the Rcuisine with the highest user preference count

    # Count user preferences for each Rcuisine
    rcuisine_pref_counts = users_cuisine_df['Rcuisine'].value_counts().to_dict()

    # Merge restaurants with their offered Rcuisines
    rest_cuisines = cuisine_df.merge(restaurants_df[['placeID']], on='placeID', how='right')

    # For each restaurant, get all its Rcuisines and their preference counts
    def get_most_preferent_rcuisine(place_rcuisines):
        # place_rcuisines: Series of Rcuisine for a single placeID
        if place_rcuisines.isnull().all():
            return None
        # For each Rcuisine, get preference count (default 0 if not present)
        counts = [(rc, rcuisine_pref_counts.get(rc, 0)) for rc in place_rcuisines]
        # Select Rcuisine with max count; if tie, pick first
        most_preferent = max(counts, key=lambda x: x[1])[0]
        return most_preferent

    # Group by placeID and aggregate Rcuisines
    most_preferent_rcuisine = (
        rest_cuisines.groupby('placeID')['Rcuisine']
        .apply(get_most_preferent_rcuisine)
        .reset_index()
        .rename(columns={'Rcuisine': 'most_preferent_Rcuisine'})
    )

    # Merge back to restaurants_df
    restaurants_df = restaurants_df.merge(most_preferent_rcuisine, on='placeID', how='left')

    return restaurants_df

# Example usage:
# restaurants_df = add_most_preferent_food_column(restaurants_df, cuisine_df, users_cuisine_df)

def add_user_payment_coverage(restaurants_df, payment_methods_df, user_payment_df):

    """
     This function adds a column to restaurants_df indicating the percentage of users
     who have at least one payment method accepted by each restaurant.
     - restaurants_df: DataFrame with restaurant information (must include 'placeID')
     - payment_methods_df: DataFrame mapping 'placeID' to accepted 'Rpayment' methods
     - user_payment_df: DataFrame mapping 'userID' to their available 'Upayment' methods
     The function computes, for each restaurant, the percent of users who can pay there.
     It returns restaurants_df with a new column: 'user_payment_coverage_percent'
     Get unique payment methods accepted by each restaurant
    """

    # Get unique payment methods accepted by each restaurant
    rest_payments = payment_methods_df.groupby('placeID')['Rpayment'].apply(set).to_dict()
    # Get unique payment methods available to each user
    user_payments = user_payment_df.groupby('userID')['Upayment'].apply(set).to_dict()
    # Precompute all users
    all_users = set(user_payments.keys())
    # For each restaurant, compute percent of users who can pay with at least one accepted method
    user_coverage = []
    for pid in restaurants_df['placeID']:
        accepted_methods = rest_payments.get(pid, set())
        if not accepted_methods:
            user_coverage.append(0.0)
            continue
        count = 0
        for user, methods in user_payments.items():
            if accepted_methods & methods:
                count += 1
        percent = (count / len(all_users)) * 100 if all_users else 0.0
        user_coverage.append(percent)
    restaurants_df['user_payment_coverage_percent'] = user_coverage
    return restaurants_df

# Example usage:
#restaurants_df = add_user_payment_coverage(restaurants_df, payment_methods_df, user_payment_df)

def left_join_with_mode_ratings(restaurants_df, ratings_df):
    
    """
    Performs a left join between restaurants_df and ratings_df on 'placeID',
    and adds three columns to the resulting DataFrame:
    - 'rating': mode of 'rating' from ratings_df for each placeID
    - 'food_rating': mode of 'food_rating' from ratings_df for each placeID
    - 'service_rating': mode of 'service_rating' from ratings_df for each placeID
    """



    # Compute the most frequent (mode) value for each rating column by placeID
    mode_ratings = ratings_df.groupby('placeID').agg({
        'rating': lambda x: x.mode().iloc[0] if not x.mode().empty else None,
        'food_rating': lambda x: x.mode().iloc[0] if not x.mode().empty else None,
        'service_rating': lambda x: x.mode().iloc[0] if not x.mode().empty else None
    }).reset_index()
    # Left join with restaurants_df
    restaurants_df = restaurants_df.merge(mode_ratings, on='placeID', how='left')
   
    return restaurants_df

# Example usage:
# restaurants_df = left_join_with_mode_ratings(restaurants_df, ratings_df)

def add_rating_count_column(restaurants_df, ratings_df):
    """
    Adds a column 'rating_count' to restaurants_df with the count of ratings for each restaurant (placeID)
    based on the ratings_df dataframe.

    Args:
    restaurants_df (pd.DataFrame): DataFrame with restaurant information (must include 'placeID')
    ratings_df (pd.DataFrame): DataFrame with ratings information (must include 'placeID')

    Returns:
    pd.DataFrame: restaurants_df with an added 'rating_count' column
    """
    # Calculate the count of ratings for each restaurant (placeID)
    ratings_count = ratings_df.groupby('placeID').size().reset_index(name='rating_count')
    # Merge the count into restaurants_df
    restaurants_df = restaurants_df.merge(ratings_count, on='placeID', how='left')
    # Fill NaN with 0 for restaurants with no ratings
    restaurants_df['rating_count'] = restaurants_df['rating_count'].fillna(0).astype(int)
    return restaurants_df

def impute_unknown_most_preferent_rcuisine(df):
    """
    For rows where 'most_preferent_Rcuisine' is 'Unknow' and 'country' is 'Mexico' or 'mexico',
    set 'most_preferent_Rcuisine' to the mode of the column (excluding 'Unknow').
    """
    # Compute the mode excluding 'Unknow'
    mode_val = df.loc[df['most_preferent_Rcuisine'].str.lower() != 'unknown', 'most_preferent_Rcuisine'].mode()
    if not mode_val.empty:
        mode_val = mode_val.iloc[0]
    else:
        mode_val = None

    mask = (
        df['most_preferent_Rcuisine'].str.lower() == 'unknown'
    ) & (
        df['country'].str.lower() == 'mexico'
    )
    df.loc[mask, 'most_preferent_Rcuisine'] = mode_val
    return df

# Apply the function to restaurants_df
#restaurants_df = impute_unknown_most_preferent_rcuisine(restaurants_df)



def reduce_to_two_dimensions_pca(df,df_scaled):
    """
    Reduces the input DataFrame to two principal components using PCA.

    Args:
        df (pd.DataFrame): The input DataFrame with numeric features.

    Returns:
        pd.DataFrame: A DataFrame with two columns ['PC1', 'PC2'] representing the first two principal components.
    """


    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(df_scaled)
    
    return pd.DataFrame(X_pca, columns=['PC1', 'PC2'], index=df.index),X_pca
    

def assign_kmeans_clusters(df, X_pca, n_clusters=3, random_state=42, cluster_col='cluster'):
    """
    Assigns KMeans cluster labels to the DataFrame based on PCA-reduced features.

    Args:
        df (pd.DataFrame): The original DataFrame to which cluster labels will be added.
        X_pca (np.ndarray or pd.DataFrame): The PCA-reduced features (shape: n_samples x 2).
        n_clusters (int): Number of clusters for KMeans.
        random_state (int): Random state for reproducibility.
        cluster_col (str): Name of the column to store cluster labels.

    Returns:
        pd.DataFrame: DataFrame with an added column for cluster labels.
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
    clusters = kmeans.fit_predict(X_pca)
    df = df.copy()
    df[cluster_col] = clusters
    return df

def select_top_k_features(X, y, k=10, score_func=f_classif):
    """
    Selects the top k features from X based on univariate statistical tests.

    Args:
        X (pd.DataFrame or np.ndarray): Feature matrix.
        y (pd.Series or np.ndarray): Target vector.
        k (int): Number of top features to select.
        score_func (callable): Scoring function (default: f_classif).

    Returns:
        X_selected (np.ndarray): Transformed feature matrix with top k features.
        selected_features (list): List of selected feature names (if X is a DataFrame).
        selector (SelectKBest): The fitted selector object.
    """
    selector = SelectKBest(score_func=score_func, k=k)
    X_selected = selector.fit_transform(X, y)
    if hasattr(X, 'columns'):
        selected_features = X.columns[selector.get_support()].tolist()
    else:
        selected_features = selector.get_support(indices=True).tolist()
    return X_selected, selected_features, selector


def calculate_woe_iv(df, feature, target):
    """
    Calculates the Weight of Evidence (WOE) and Information Value (IV) for a given feature with respect to a binary target.

    Args:
        df (pd.DataFrame): The input DataFrame containing the feature and target columns.
        feature (str): The name of the feature column for which WOE and IV are to be calculated.
        target (str): The name of the binary target column (should contain only two unique values).

    Returns:
        pd.DataFrame: A DataFrame containing the WOE values for each category of the feature.
        float: The Information Value (IV) for the feature.

    Notes:
        - 'good' and 'bad' are assigned based on the unique values in the target column.
        - A small epsilon is added to avoid division by zero.
        - WOE is useful for feature transformation in credit scoring and risk modeling.
        - IV is a measure of the predictive power of the feature.
    """
    eps = 0.0001  # to avoid division by zero
    df_temp = pd.crosstab(df[feature], df[target])
    df_temp.columns = ['good', 'bad']
    df_temp['dist_good'] = df_temp['good'] / df_temp['good'].sum()
    df_temp['dist_bad'] = df_temp['bad'] / df_temp['bad'].sum()
    df_temp['woe'] = np.log((df_temp['dist_good'] + eps) / (df_temp['dist_bad'] + eps))
    df_temp['iv'] = (df_temp['dist_good'] - df_temp['dist_bad']) * df_temp['woe']
    iv = df_temp['iv'].sum()
    return df_temp[['woe']], iv