import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set the style for the plots
sns.set(style="whitegrid")

def load_data(filepath):
    """Loads the dataset from the given filepath."""
    try:
        df = pd.read_csv(filepath)
        print(f"Data loaded successfully. Shape: {df.shape}")
        return df
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        return None

def preprocess_data(df):
    """
    Performs preprocessing on the dataframe:
    - Handling missing values
    - Date conversion
    - Feature extraction
    - Duplicate removal
    """
    print("\n--- Preprocessing Data ---")
    
    # Check for null values
    print("Missing values before processing:")
    print(df.isnull().sum())
    
    # Smarter missing value handling instead of indiscriminate dropna()
    # 1. Drop rows entirely if critical target fields (like Sales, Order Date, Customer ID) are missing
    critical_cols = ['Sales', 'Order Date', 'Customer ID', 'Order ID']
    cols_to_check = [col for col in critical_cols if col in df.columns]
    if cols_to_check:
        df = df.dropna(subset=cols_to_check)
        
    # 2. Impute missing numerical data with median
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())
        
    # 3. Impute missing categorical data with 'Unknown'
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        df[col] = df[col].fillna('Unknown')

    # Convert Date columns to datetime
    if 'Order Date' in df.columns:
        df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True, errors='coerce')
    if 'Ship Date' in df.columns:
        df['Ship Date'] = pd.to_datetime(df['Ship Date'], dayfirst=True, errors='coerce')
        
    # Extract Year and Month from Order Date for analysis
    if 'Order Date' in df.columns:
        df['Order Year'] = df['Order Date'].dt.year
        df['Order Month'] = df['Order Date'].dt.month_name()

    # Drop duplicates
    initial_rows = len(df)
    df = df.drop_duplicates()
    print(f"Removed {initial_rows - len(df)} duplicate rows.")
    
    print("Data types after preprocessing:")
    print(df.dtypes)
    
    return df

def analyze_data(df):
    """
    Performs basic data analysis:
    - Summary statistics
    - Unique values in categorical columns
    """
    print("\n--- Data Analysis ---")
    
    # Summary statistics for numeric columns
    print("Summary Statistics:")
    print(df.describe())
    
    # Analyze 'Sales' if present
    if 'Sales' in df.columns:
        print(f"\nTotal Sales: {df['Sales'].sum():,.2f}")
        print(f"Average Sales per Order: {df['Sales'].mean():,.2f}")

    # Unique values count for categorical columns
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if df[col].nunique() < 20: # Only print if not too many unique values
            print(f"\nValue counts for {col}:")
            print(df[col].value_counts())

def visualize_data(df):
    """
    Creates various visualizations and saves them to a 'plots' directory.
    """
    print("\n--- Visualizing Data ---")
    
    # Create plots directory if it doesn't exist
    import os
    if not os.path.exists('plots'):
        os.makedirs('plots')
    
    # 1. Sales Distribution
    if 'Sales' in df.columns:
        plt.figure(figsize=(10, 6))
        sns.histplot(df['Sales'], bins=50, kde=True)
        plt.title('Distribution of Sales')
        plt.xlabel('Sales')
        plt.ylabel('Frequency')
        plt.savefig('plots/sales_distribution.png')
        plt.close()
        print("Saved plots/sales_distribution.png")

    # 2. Sales by Category
    if 'Category' in df.columns and 'Sales' in df.columns:
        plt.figure(figsize=(10, 6))
        category_sales = df.groupby('Category')['Sales'].sum().reset_index()
        sns.barplot(x='Category', y='Sales', data=category_sales, palette='viridis')
        plt.title('Total Sales by Category')
        plt.xlabel('Category')
        plt.ylabel('Total Sales')
        plt.savefig('plots/sales_by_category.png')
        plt.close()
        print("Saved plots/sales_by_category.png")

    # 3. Monthly Sales Trend (if date exists)
    if 'Order Date' in df.columns and 'Sales' in df.columns:
        df_sorted = df.sort_values('Order Date')
        monthly_sales = df_sorted.set_index('Order Date').resample('M')['Sales'].sum()
        
        plt.figure(figsize=(14, 7))
        monthly_sales.plot()
        plt.title('Monthly Sales Trend')
        plt.xlabel('Date')
        plt.ylabel('Sales')
        plt.grid(True)
        plt.savefig('plots/monthly_sales_trend.png')
        plt.close()
        print("Saved plots/monthly_sales_trend.png")

    # 4. Correlation Heatmap (Numeric only)
    plt.figure(figsize=(10, 8))
    numeric_df = df.select_dtypes(include=['float64', 'int64'])
    corr = numeric_df.corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Heatmap')
    plt.savefig('plots/correlation_heatmap.png')
    plt.close()
    print("Saved plots/correlation_heatmap.png")
    
    # 5. Sales by Sub-Category
    if 'Sub-Category' in df.columns and 'Sales' in df.columns:
        plt.figure(figsize=(14, 8))
        sub_cat_sales = df.groupby('Sub-Category')['Sales'].sum().sort_values(ascending=False).reset_index()
        sns.barplot(y='Sub-Category', x='Sales', data=sub_cat_sales, palette='magma')
        plt.title('Total Sales by Sub-Category')
        plt.xlabel('Total Sales')
        plt.ylabel('Sub-Category')
        plt.savefig('plots/sales_by_subcategory.png')
        plt.close()
        print("Saved plots/sales_by_subcategory.png")

def main():
    file_path = 'train.csv' # Assuming the file is in the same directory
    
    df = load_data(file_path)
    
    if df is not None:
        df = preprocess_data(df)
        analyze_data(df)
        visualize_data(df)

if __name__ == "__main__":
    main()
