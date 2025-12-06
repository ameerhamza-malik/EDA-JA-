import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib
from data_preprocessing import prepare_data_for_training

def train_and_evaluate():
    # 1. Get processed data
    print("Preparing data...")
    # This calls the function we defined in the previous step
    X_train, X_test, y_train, y_test, preprocessor = prepare_data_for_training('labeled_ja4_dataset1.csv')
    
    # 2. Initialize Model
    # Using Random Forest with balanced class weights to handle the 77/23 imbalance
    # n_jobs=-1 uses all available CPU cores for faster training
    print("Initializing Random Forest Classifier...")
    rf_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight='balanced',
        n_jobs=-1, 
        verbose=1
    )
    
    # 3. Train Model
    print("Training model (this may take a while)...")
    rf_model.fit(X_train, y_train)
    
    # 4. Evaluate Model
    print("Evaluating model...")
    y_pred = rf_model.predict(X_test)
    y_pred_proba = rf_model.predict_proba(X_test)[:, 1]
    
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred))
    
    print("\n--- Confusion Matrix ---")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    try:
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        print(f"\nROC AUC Score: {roc_auc:.4f}")
    except Exception as e:
        print(f"Could not calculate ROC AUC: {e}")
    
    # 5. Feature Importance
    print("\n--- Top 20 Feature Importances ---")
    feature_importances = pd.DataFrame({
        'feature': X_train.columns,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(feature_importances.head(20))
    
    # 6. Save Model
    print("\nSaving model...")
    joblib.dump(rf_model, 'malicious_server_detector_rf.pkl')
    joblib.dump(preprocessor, 'preprocessor.pkl')
    print("Model saved to 'malicious_server_detector_rf.pkl'")
    print("Preprocessor saved to 'preprocessor.pkl'")

if __name__ == "__main__":
    train_and_evaluate()
