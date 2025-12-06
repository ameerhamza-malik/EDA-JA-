import pandas as pd
import joblib
from sklearn.metrics import classification_report, confusion_matrix

def predict_new_data(filepath, model_path='malicious_server_detector_rf.pkl', preprocessor_path='preprocessor.pkl'):
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath, low_memory=False)
    
    # 1. Preprocessing steps that were done BEFORE the pipeline
    # We must drop the same columns we dropped during training
    cols_to_drop = ['src_ip', 'dst_ip', 'Mitre_Tactics', 'Mitre_Techniques', 'ja4l_c', 'ja4l_s']
    # Only drop if they exist in the new data
    existing_cols_to_drop = [col for col in cols_to_drop if col in df.columns]
    print(f"Dropping columns: {existing_cols_to_drop}")
    df_processed = df.drop(columns=existing_cols_to_drop)
    
    # Check if Label exists (for evaluation)
    y_true = None
    if 'Label' in df_processed.columns:
        print("Label column found. Will evaluate performance.")
        y_true = df_processed['Label']
        X_new = df_processed.drop(columns=['Label'])
    else:
        print("No Label column found. Performing pure prediction.")
        X_new = df_processed
        
    # 2. Load Model and Preprocessor
    print("Loading model and preprocessor...")
    try:
        model = joblib.load(model_path)
        preprocessor = joblib.load(preprocessor_path)
    except FileNotFoundError:
        print("Error: Model or preprocessor file not found. Make sure you have trained the model first.")
        return

    # 3. Transform Data
    print("Transforming data...")
    try:
        # The preprocessor expects the same columns as training data
        # We need to ensure X_new has the same columns (minus the ones we dropped)
        # Note: The preprocessor handles missing values and encoding, but input columns must match
        X_transformed = preprocessor.transform(X_new)
    except Exception as e:
        print(f"Error during transformation: {e}")
        print("Ensure the test data has the same columns as the training data.")
        return

    # 4. Predict
    print("Predicting...")
    predictions = model.predict(X_transformed)
    probabilities = model.predict_proba(X_transformed)[:, 1]
    
    # 5. Results
    results_df = df.copy() # Use original df to keep IDs like IP if needed for report
    results_df['Predicted_Label'] = predictions
    results_df['Malicious_Probability'] = probabilities
    
    print("\n--- Prediction Summary ---")
    print(results_df['Predicted_Label'].value_counts())
    
    if y_true is not None:
        print("\n--- Evaluation on Test Data ---")
        print(classification_report(y_true, predictions))
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_true, predictions))
    
    # Save results
    output_file = 'prediction_results.csv'
    results_df.to_csv(output_file, index=False)
    print(f"\nPredictions saved to {output_file}")

if __name__ == "__main__":
    predict_new_data('test1.csv')
