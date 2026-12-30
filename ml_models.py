import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.linear_model import ElasticNet
# Try to import XGBoost and LightGBM gracefully since they are external C++ libraries
try:
    from xgboost import XGBRegressor
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    
try:
    from lightgbm import LGBMRegressor
    LGBM_AVAILABLE = True
except ImportError:
    LGBM_AVAILABLE = False

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split

def prepare_timeseries_data(df, lag_months=3):
    """
    Prepares historical sales data for time series forecasting using lag logic.
    Groups sales by month and creates feature variables based on past months.
    """
    if 'Order Date' not in df.columns or 'Sales' not in df.columns:
         return None
         
    # Ensure Order Date is datetime
    df['Order Date'] = pd.to_datetime(df['Order Date'], errors='coerce')
    df = df.dropna(subset=['Order Date'])
    
    # Sort and group by Month end
    df_sorted = df.sort_values('Order Date')
    df_time = df_sorted.set_index('Order Date')
    
    try:
        monthly_sales = df_time.resample('ME')['Sales'].sum().reset_index()
    except ValueError:
        monthly_sales = df_time.resample('M')['Sales'].sum().reset_index()
        
    if len(monthly_sales) <= lag_months:
        return None  # Not enough data to create lags
        
    # Create lag features for Random Forest
    for i in range(1, lag_months + 1):
        monthly_sales[f'Lag_{i}'] = monthly_sales['Sales'].shift(i)
        
    monthly_sales['Month_Index'] = monthly_sales['Order Date'].dt.month
    
    # Drop rows with NaN (the first few months won't have lag data)
    monthly_sales_clean = monthly_sales.dropna().copy()
    
    return monthly_sales_clean, monthly_sales # Return both clean (for training) and raw (for prediction)

def train_model(monthly_sales_clean, model_name='Random Forest', lag_months=3):
    """
    Trains a selected machine learning model on the engineered time-series data.
    """
    if monthly_sales_clean is None or monthly_sales_clean.empty:
        return None, None
        
    features = [f'Lag_{i}' for i in range(1, lag_months + 1)] + ['Month_Index']
    
    X = monthly_sales_clean[features]
    y = monthly_sales_clean['Sales']
    
    # Chronological split for time series
    # 80% for training, 20% for testing
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    # Instantiate the selected model
    if model_name == 'Random Forest':
        model = RandomForestRegressor(n_estimators=100, random_state=42)
    elif model_name == 'Gradient Boosting':
        model = GradientBoostingRegressor(n_estimators=100, random_state=42)
    elif model_name == 'XGBoost':
        if not XGB_AVAILABLE:
            raise ImportError("XGBoost is not installed.")
        model = XGBRegressor(n_estimators=100, random_state=42)
    elif model_name == 'LightGBM':
        if not LGBM_AVAILABLE:
            raise ImportError("LightGBM is not installed.")
        # verbose=-1 suppresses output warnings
        model = LGBMRegressor(n_estimators=100, random_state=42, verbose=-1)
    elif model_name == 'Support Vector Regression (SVR)':
        # SVR benefits heavily from scaling, but for simplicity here we keep pipeline similar.
        # It's an internal function.
        model = SVR(kernel='rbf', C=100000, gamma='scale') 
    elif model_name == 'ElasticNet (Linear)':
        model = ElasticNet(random_state=42)
    else:
        raise ValueError(f"Unknown model name: {model_name}")
        
    # Train and evaluate on split data
    model.fit(X_train, y_train)
    
    train_predictions = model.predict(X_train)
    train_rmse = np.sqrt(mean_squared_error(y_train, train_predictions))
    train_mae = mean_absolute_error(y_train, train_predictions)
    train_r2 = r2_score(y_train, train_predictions)
    
    # Calculate Test Metrics
    test_predictions = model.predict(X_test)
    test_rmse = np.sqrt(mean_squared_error(y_test, test_predictions))
    test_mae = mean_absolute_error(y_test, test_predictions)
    test_r2 = r2_score(y_test, test_predictions)
    
    # Retrain on full data for forecasting
    model.fit(X, y)
    
    train_metrics = {'RMSE': train_rmse, 'MAE': train_mae, 'R2': train_r2}
    test_metrics = {'RMSE': test_rmse, 'MAE': test_mae, 'R2': test_r2}
    
    return model, train_metrics, test_metrics

def predict_future_sales(model, raw_monthly_sales, periods=6, lag_months=3):
    """
    Predicts future sales iteratively using the provided model.
    """
    if model is None or raw_monthly_sales is None or raw_monthly_sales.empty:
        return None
        
    # Get the last chronological date to start predicting from
    last_date = raw_monthly_sales['Order Date'].iloc[-1]
    
    # Identify freq string
    freq_str = 'ME'
    try:
        pd.date_range(start=last_date, periods=2, freq='ME')
    except ValueError:
        freq_str = 'M'
        
    # Generate future dates
    future_dates = pd.date_range(start=last_date + pd.offsets.MonthEnd(1), periods=periods, freq=freq_str)
    
    # Need the last known 'lag_months' sales to start predicting
    recent_sales = list(raw_monthly_sales['Sales'].iloc[-lag_months:])
    
    future_predictions = []
    
    for date in future_dates:
        # Build features for this step
        features_dict = {}
        for i in range(1, lag_months + 1):
            features_dict[f'Lag_{i}'] = [recent_sales[-i]]
            
        features_dict['Month_Index'] = [date.month]
        
        X_pred = pd.DataFrame(features_dict)
        
        # Predict
        pred_val = model.predict(X_pred)[0]
        future_predictions.append(pred_val)
        
        # Append to our running history for the next iteration (sliding window)
        recent_sales.append(pred_val)
        recent_sales = recent_sales[1:] # Keep array size constant
        
    future_df = pd.DataFrame({
        'Order Date': future_dates,
        'Sales': future_predictions,
        'Type': 'Predicted'
    })
    
    return future_df

def calculate_rfm(df):
    """
    Calculates Recency, Frequency, and Monetary scores for Customers.
    """
    if 'Customer ID' not in df.columns or 'Order Date' not in df.columns or 'Sales' not in df.columns or 'Order ID' not in df.columns:
        return None
        
    df['Order Date'] = pd.to_datetime(df['Order Date'], errors='coerce')
    df = df.dropna(subset=['Order Date'])
    
    # Calculate snapshot date (one day after the last transaction in the dataset)
    snapshot_date = df['Order Date'].max() + pd.Timedelta(days=1)
    
    # Aggregate data by Customer ID
    rfm = df.groupby('Customer ID').agg({
        'Order Date': lambda x: (snapshot_date - x.max()).days, # Recency
        'Order ID': 'nunique',                                  # Frequency
        'Sales': 'sum'                                          # Monetary
    }).reset_index()
    
    rfm.rename(columns={
        'Order Date': 'Recency',
        'Order ID': 'Frequency',
        'Sales': 'Monetary'
    }, inplace=True)
    
    return rfm

def perform_kmeans_clustering(rfm_df, n_clusters=3):
    """
    Performs K-Means clustering on the RFM dataset to group customers.
    """
    if rfm_df is None or rfm_df.empty:
        return None
        
    # We only scale the numeric RFM columns
    features = rfm_df[['Recency', 'Frequency', 'Monetary']]
    
    # Standardize the data
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(features)
    
    # Apply K-Means
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    rfm_df['Cluster_Label'] = kmeans.fit_predict(rfm_scaled)
    
    # Map raw cluster numbers to human-readable segments
    # We will assume that high Monetary & Frequency with low Recency = High Value
    # We can infer value based on mean Monetary per cluster
    cluster_means = rfm_df.groupby('Cluster_Label')['Monetary'].mean().sort_values()
    
    # Create mapping: lowest mean -> 'Low Value', middle -> 'Average Value', highest -> 'High Value'
    # This works specifically for 3 clusters
    mapping = {
        cluster_means.index[0]: 'Low Value',
        cluster_means.index[1]: 'Average Value',
        cluster_means.index[2]: 'High Value'
    }
    rfm_df['Segment'] = rfm_df['Cluster_Label'].map(mapping)
        
    return rfm_df
