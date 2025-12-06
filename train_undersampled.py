import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib
from data_preprocessing import prepare_data_for_training

def undersample_data(X, y, target_minority_ratio):
    """
    Undersamples the majority class (0) to achieve the target minority (1) ratio.
    target_minority_ratio: float, e.g., 0.40 for 40% malicious, 60% benign.
    """
    # Combine for easier sampling
    data = X.copy()
    data['Label'] = y
    
    # Separate classes
    minority_data = data[data['Label'] == 1]
    majority_data = data[data['Label'] == 0]
    
    n_minority = len(minority_data)
    
    # Calculate required majority count
    # target_ratio = n_minority / (n_minority + n_majority_new)
    # n_minority + n_majority_new = n_minority / target_ratio
    # n_majority_new = (n_minority / target_ratio) - n_minority
    
    n_majority_new = int((n_minority / target_minority_ratio) - n_minority)
    
    print(f"Undersampling: Target Ratio {target_minority_ratio:.2f}")
    print(f"Minority count: {n_minority}")
    print(f"Original Majority count: {len(majority_data)}")
    print(f"New Majority count: {n_majority_new}")
    
    if n_majority_new > len(majority_data):
        print("Warning: Target ratio requires more majority samples than available. Returning original.")
        return X, y
        
    # Sample majority
    majority_downsampled = majority_data.sample(n=n_majority_new, random_state=42)
    
    # Combine
    undersampled_data = pd.concat([minority_data, majority_downsampled])
    
    # Shuffle
    undersampled_data = undersampled_data.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Split back
    y_resampled = undersampled_data['Label']
    X_resampled = undersampled_data.drop(columns=['Label'])
    
    return X_resampled, y_resampled

def train_and_evaluate_ratio(X_train, y_train, X_test, y_test, ratio, ratio_name):
    print(f"\n{'='*20} Training for {ratio_name} (Malicious: {ratio:.0%}) {'='*20}")
    
    # Undersample
    X_train_res, y_train_res = undersample_data(X_train, y_train, ratio)
    
    print(f"Training set shape after resampling: {X_train_res.shape}")
    print(y_train_res.value_counts(normalize=True))
    
    # Initialize Model (No class_weight='balanced' this time, as we manually balanced)
    rf_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
    
    # Train
    rf_model.fit(X_train_res, y_train_res)
    
    # Evaluate
    print(f"Evaluating {ratio_name} model on ORIGINAL Test Set...")
    y_pred = rf_model.predict(X_test)
    y_pred_proba = rf_model.predict_proba(X_test)[:, 1]
    
    print(classification_report(y_test, y_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print(f"ROC AUC: {roc_auc_score(y_test, y_pred_proba):.4f}")
    
    # Save
    filename = f'malicious_server_detector_rf_{ratio_name}.pkl'
    joblib.dump(rf_model, filename)
    print(f"Model saved to {filename}")

def main():
    # 1. Get processed data (Original Split)
    print("Preparing data (Original Split)...")
    # We don't need the preprocessor here as we are just training new models on the same processed data
    X_train, X_test, y_train, y_test, _ = prepare_data_for_training('labeled_ja4_dataset1.csv')
    
    # Scenario 1: 60% Benign, 40% Malicious -> Target Ratio for Malicious = 0.40
    train_and_evaluate_ratio(X_train, y_train, X_test, y_test, 0.40, "60_40")
    
    # Scenario 2: 70% Benign, 30% Malicious -> Target Ratio for Malicious = 0.30
    train_and_evaluate_ratio(X_train, y_train, X_test, y_test, 0.30, "70_30")

if __name__ == "__main__":
    main()
