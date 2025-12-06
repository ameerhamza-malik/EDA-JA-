import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

def prepare_data_for_training(filepath):
    print("Loading dataset...")
    df = pd.read_csv(filepath, low_memory=False)
    
    # 1. Drop Duplicates
    initial_rows = len(df)
    df = df.drop_duplicates()
    print(f"Dropped {initial_rows - len(df)} duplicate rows.")
    
    # 2. Drop Constant Columns
    # (Columns with only 1 unique value)
    constant_cols = [col for col in df.columns if df[col].nunique() <= 1]
    df = df.drop(columns=constant_cols)
    print(f"Dropped {len(constant_cols)} constant columns: {constant_cols}")
    
    # 3. Drop High Cardinality / ID / Leakage Columns
    # - src_ip, dst_ip: Identifiers, usually not generalizable
    # - Mitre_Tactics, Mitre_Techniques: Likely target leakage or metadata not available at inference
    # - ja4l_c, ja4l_s: Very high cardinality strings
    cols_to_drop = ['src_ip', 'dst_ip', 'Mitre_Tactics', 'Mitre_Techniques', 'ja4l_c', 'ja4l_s']
    # Only drop if they exist
    cols_to_drop = [col for col in cols_to_drop if col in df.columns]
    df = df.drop(columns=cols_to_drop)
    print(f"Dropped specific columns: {cols_to_drop}")
    
    # 4. Separate Target and Features
    if 'Label' not in df.columns:
        raise ValueError("Target column 'Label' not found!")
        
    X = df.drop(columns=['Label'])
    y = df['Label']
    
    # 5. Identify Feature Types
    # Numeric features
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    # Categorical features
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()
    
    print(f"Numeric features: {len(numeric_features)}")
    print(f"Categorical features: {len(categorical_features)}")
    
    # 6. Preprocessing Pipelines
    
    # Numeric: Impute missing with median (robust to outliers), then Scale
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # Categorical: Impute missing with 'missing', then OneHotEncode
    # handle_unknown='ignore' is crucial for production to handle new categories gracefully
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)) 
    ])
    
    # Combine
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        verbose_feature_names_out=False # Keep column names clean
    )
    
    # 7. Split Data
    # Stratify is important because of class imbalance (77% vs 23%)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Preprocessing data...")
    # Fit on Train, Transform on Train and Test
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # Get feature names after encoding
    try:
        feature_names = preprocessor.get_feature_names_out()
    except AttributeError:
        feature_names = None # Older sklearn versions
        
    # Convert back to DataFrame for readability (optional, but good for checking)
    X_train_df = pd.DataFrame(X_train_processed, columns=feature_names)
    X_test_df = pd.DataFrame(X_test_processed, columns=feature_names)
    
    print("Data preparation complete!")
    print(f"Training set shape: {X_train_df.shape}")
    print(f"Test set shape: {X_test_df.shape}")
    
    return X_train_df, X_test_df, y_train, y_test, preprocessor

if __name__ == "__main__":
    try:
        X_train, X_test, y_train, y_test, preprocessor = prepare_data_for_training('labeled_ja4_dataset.csv')
        
        # Save processed data (optional)
        X_train.to_csv('X_train.csv', index=False)
        y_train.to_csv('y_train.csv', index=False)
        X_test.to_csv('X_test.csv', index=False)
        y_test.to_csv('y_test.csv', index=False)
        
        print("\nReady for model training!")
        
    except Exception as e:
        print(f"An error occurred: {e}")
