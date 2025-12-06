import pandas as pd

# Load the dataset
try:
    df = pd.read_csv('labeled_ja4_dataset.csv')
    
    print("--- First 5 rows ---")
    print(df.head())
    
    print("\n--- Info ---")
    print(df.info())
    
    print("\n--- Describe ---")
    print(df.describe(include='all'))
    
    print("\n--- Missing Values ---")
    print(df.isnull().sum())

except Exception as e:
    print(f"Error loading or processing data: {e}")
