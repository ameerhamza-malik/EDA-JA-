import pandas as pd

df = pd.read_csv('labeled_ja4_dataset.csv', low_memory=False)

# Check cardinality of object columns (potential categorical features)
print("--- Object Columns Cardinality ---")
object_cols = df.select_dtypes(include=['object']).columns
for col in object_cols:
    print(f"{col}: {df[col].nunique()} unique values")

# Check for timestamp columns
print("\n--- Potential Timestamp Columns ---")
# Look for columns with 'time' or 'date' in the name
time_cols = [col for col in df.columns if 'time' in col.lower() or 'date' in col.lower()]
print(time_cols)
