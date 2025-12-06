import pandas as pd
import numpy as np

# Load the dataset with low_memory=False to handle mixed types warning
df = pd.read_csv('labeled_ja4_dataset.csv', low_memory=False)

print("--- Target Variable Distribution ---")
if 'Label' in df.columns:
    print(df['Label'].value_counts(normalize=True))
    print(df['Label'].value_counts())
else:
    print("Label column not found!")

print("\n--- Mixed Type Columns ---")
# Columns 8, 32, 34, 35 were reported as mixed types. Let's inspect them.
# Note: indices are 0-based, so 8 is the 9th column.
mixed_cols_indices = [8, 32, 34, 35]
if len(df.columns) > max(mixed_cols_indices):
    for i in mixed_cols_indices:
        col_name = df.columns[i]
        print(f"Column {i} ({col_name}):")
        print(df[col_name].unique()[:10]) # Print first 10 unique values
        print(f"Type: {df[col_name].dtype}")

print("\n--- Constant Columns ---")
constant_cols = [col for col in df.columns if df[col].nunique() <= 1]
print(f"Number of constant columns: {len(constant_cols)}")
print(constant_cols)

print("\n--- Missing Values Analysis ---")
# Check if missing values in Mitre columns correlate with Label=0 (benign)
if 'Mitre_Tactics' in df.columns and 'Label' in df.columns:
    print("Missing Mitre_Tactics by Label:")
    print(df[df['Mitre_Tactics'].isnull()]['Label'].value_counts())
    print("Non-missing Mitre_Tactics by Label:")
    print(df[df['Mitre_Tactics'].notnull()]['Label'].value_counts())

print("\n--- Duplicate Rows ---")
duplicates = df.duplicated().sum()
print(f"Number of duplicate rows: {duplicates}")

print("\n--- Data Types Summary ---")
print(df.dtypes.value_counts())

# Correlation with Label (if Label is numeric)
if 'Label' in df.columns and pd.api.types.is_numeric_dtype(df['Label']):
    print("\n--- Top 10 Correlations with Label ---")
    # Select only numeric columns for correlation
    numeric_df = df.select_dtypes(include=[np.number])
    correlations = numeric_df.corr()['Label'].sort_values(ascending=False)
    print(correlations.head(10))
    print(correlations.tail(10))
