import os
import pandas as pd
import pickle
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

def load_real_data(file_path):
    """Load the real CIC-IDS2017 dataset from a CSV file."""
    df = pd.read_csv(file_path, low_memory=False)
    return df

def clean_data(df):
    """Clean the dataset: remove duplicates, handle missing values."""
    df = df.drop_duplicates()
    num_cols = df.select_dtypes(include=['float64', 'int64']).columns
    cat_cols = df.select_dtypes(include=['object']).columns
    df[num_cols] = df[num_cols].fillna(0)
    df[cat_cols] = df[cat_cols].fillna('unknown')
    if 'label' in df.columns:
        df['label'] = df['label'].astype(int)
    return df

def transform_data(df, num_features, cat_features, save_path='data/processed/'):
    """Transform data: normalize numerical features, encode categorical features."""
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', MinMaxScaler(), num_features),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=True), cat_features)
        ])
    X = preprocessor.fit_transform(df.drop(['label', 'Label'], axis=1, errors='ignore'))
    y = df['label'] if 'label' in df.columns else df['Label']
    os.makedirs(save_path, exist_ok=True)
    with open(f'{save_path}transformed_X.pkl', 'wb') as f:
        pickle.dump(X, f)
    with open(f'{save_path}y.pkl', 'wb') as f:
        pickle.dump(y, f)
    with open(f'{save_path}preprocessor.pkl', 'wb') as f:
        pickle.dump(preprocessor, f)
    return X, y, preprocessor

def save_model(model, file_path='results/model_rf.pkl'):
    """Save a trained model to a file."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    try:
        with open(file_path, 'wb') as f:
            pickle.dump(model, f)
        if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
            print(f"Model successfully saved to {file_path}")
        else:
            raise IOError(f"Failed to save model to {file_path}. File size is 0 or not created.")
    except Exception as e:
        print(f"Error saving model to {file_path}: {e}")
        raise IOError(f"Model save failed: {e}")