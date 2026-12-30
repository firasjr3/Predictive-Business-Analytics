import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from data_analysis import load_data, preprocess_data
from ml_models import prepare_timeseries_data, train_model, predict_future_sales, calculate_rfm, perform_kmeans_clustering
import plotly.express as px

# Set page configuration for wider layout and title
st.set_page_config(page_title="EDA Dashboard", page_icon="📊", layout="wide")

# Customizing seaborn style for attractive visualizations
sns.set_theme(style="whitegrid", palette="muted")

@st.cache_data
def get_data(dataset_filename):
    """Loads and preprocesses data using the existing data_analysis.py script."""
    # Read the provided file
    df = load_data(dataset_filename)
    if df is not None:
        # Suppress prints by capturing output if necessary or simply call the function
        # since it's just printing to console and processing the data
        df = preprocess_data(df)
    return df

def main():
    st.title("📊 Interactive Business Data Dashboard")
    st.markdown("Exploring the selected dataset interactively.")

    # Dataset Selection
    dataset_options = {
        "Real Data": "train.csv",
        "Mock Data": "mock_train.csv"
    }
    st.sidebar.header("📁 Dataset Selection")
    selected_label = st.sidebar.selectbox("Choose Dataset", options=list(dataset_options.keys()))
    selected_filename = dataset_options[selected_label]

    # Load data
    df = get_data(selected_filename)
    
    if df is None or df.empty:
        st.error(f"Failed to load or preprocess data. Please check if `{selected_filename}` exists and is formatted correctly.")
        return
        
    # --- Interactive sidebar filters ---
    st.sidebar.header("🔍 Filter Options")
    
    filtered_df = df.copy()

    # Get all possible meaningful object columns and specifically year/date related
    prioritized_cols = ['Region', 'Category', 'Sub-Category', 'Segment', 'Ship Mode', 'State', 'City', 'Order Year']
    
    filter_cols = {}
    for col in prioritized_cols:
         if col in df.columns:
              filter_cols[col] = col

    # Apply filters dynamically
    for col, label in filter_cols.items():
        if col in df.columns:
            unique_vals = sorted([v for v in filtered_df[col].unique() if pd.notna(v)])
            selected_vals = st.sidebar.multiselect(
                f"Select {label}", 
                options=unique_vals, 
                default=[]
            )
            if selected_vals:
                filtered_df = filtered_df[filtered_df[col].isin(selected_vals)]
                
    # Sales range slider
    if 'Sales' in filtered_df.columns and not filtered_df.empty:
        min_sales = float(df['Sales'].min())
        max_sales = float(df['Sales'].max())
        if min_sales < max_sales:
            sales_range = st.sidebar.slider(
                "Select Sales Range",
                min_value=min_sales,
                max_value=max_sales,
                value=(min_sales, max_sales)
            )
            filtered_df = filtered_df[(filtered_df['Sales'] >= sales_range[0]) & (filtered_df['Sales'] <= sales_range[1])]

    if filtered_df.empty:
        st.warning("No data matches the selected filters. Please adjust your criteria in the sidebar.")
        return
        
    # --- Display key metrics ---
    st.markdown("---")
    st.subheader("🔑 Key Metrics")
    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
    with metric_col1:
        if 'Sales' in filtered_df.columns:
            total_sales = filtered_df['Sales'].sum()
            st.metric("Total Sales", f"${total_sales:,.2f}")
        else:
            st.metric("Total Rows", f"{len(filtered_df):,}")
    with metric_col2:
        if 'Sales' in filtered_df.columns:
            avg_sales = filtered_df['Sales'].mean()
            st.metric("Average Sales", f"${avg_sales:,.2f}")
        else:
            st.metric("Total Columns", f"{len(filtered_df.columns):,}")
    with metric_col3:
        num_orders = filtered_df['Order ID'].nunique() if 'Order ID' in filtered_df.columns else len(filtered_df)
        st.metric("Unique Orders", f"{num_orders:,}")
    with metric_col4:
        num_customers = filtered_df['Customer ID'].nunique() if 'Customer ID' in filtered_df.columns else len(filtered_df)
        st.metric("Unique Customers", f"{num_customers:,}")
    st.markdown("---")
    
    # --- Visualizations ---
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        if 'Sales' in filtered_df.columns:
            st.subheader("Sales Distribution")
            fig1, ax1 = plt.subplots(figsize=(8, 5))
            sns.histplot(filtered_df['Sales'], kde=True, ax=ax1, color="skyblue", bins=30)
            st.pyplot(fig1)
    with chart_col2:
        if 'Category' in filtered_df.columns and 'Sales' in filtered_df.columns:
            st.subheader("Total Sales by Category")
            sales_by_cat = filtered_df.groupby('Category')['Sales'].sum().reset_index()
            fig2, ax2 = plt.subplots(figsize=(8, 5))
            sns.barplot(data=sales_by_cat, x='Category', y='Sales', ax=ax2, palette="viridis")
            st.pyplot(fig2)
            
    st.markdown("<br>", unsafe_allow_html=True)
    chart_col3, chart_col4 = st.columns(2)
    with chart_col3:
        if 'Sub-Category' in filtered_df.columns and 'Sales' in filtered_df.columns:
            st.subheader("Total Sales by Sub-Category")
            sales_by_subcat = filtered_df.groupby('Sub-Category')['Sales'].sum().reset_index().sort_values(by='Sales', ascending=False)
            fig3, ax3 = plt.subplots(figsize=(8, 6))
            sns.barplot(data=sales_by_subcat, x='Sales', y='Sub-Category', ax=ax3, palette="magma")
            st.pyplot(fig3)
    with chart_col4:
        if 'Order Date' in filtered_df.columns and 'Sales' in filtered_df.columns:
            st.subheader("Monthly Sales Trend")
            df_sorted = filtered_df.sort_values('Order Date').dropna(subset=['Order Date'])
            if not df_sorted.empty:
                df_time = df_sorted.set_index('Order Date')
                try:
                    monthly_sales = df_time.resample('ME')['Sales'].sum().reset_index()
                except ValueError:
                    monthly_sales = df_time.resample('M')['Sales'].sum().reset_index()
                fig4, ax4 = plt.subplots(figsize=(8, 6))
                sns.lineplot(data=monthly_sales, x='Order Date', y='Sales', ax=ax4, marker='o', color="coral")
                plt.xticks(rotation=45)
                st.pyplot(fig4)
                
    st.markdown("---")
    chart_col5, chart_col6 = st.columns(2)
    with chart_col5:
        if 'Region' in filtered_df.columns and 'Sales' in filtered_df.columns:
            st.subheader("Total Sales by Region")
            sales_by_reg = filtered_df.groupby('Region')['Sales'].sum().reset_index().sort_values(by='Sales', ascending=False)
            fig5, ax5 = plt.subplots(figsize=(8, 5))
            sns.barplot(data=sales_by_reg, x='Region', y='Sales', ax=ax5, palette="Set2")
            st.pyplot(fig5)
    with chart_col6:
        st.subheader("🔥 Correlation Heatmap")
        numeric_cols = filtered_df.select_dtypes(include=['float64', 'int64'])
        cols_to_drop = [c for c in numeric_cols.columns if 'ID' in c or 'Year' in c or 'Postal Code' in c]
        numeric_cols_for_corr = numeric_cols.drop(columns=cols_to_drop, errors='ignore')
        if len(numeric_cols_for_corr.columns) > 1:
            fig6, ax6 = plt.subplots(figsize=(8, 5))
            corr_matrix = numeric_cols_for_corr.corr()
            sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", ax=ax6)
            st.pyplot(fig6)
            
    with st.expander("View Filtered Raw Data"):
        st.dataframe(filtered_df, use_container_width=True)

    # --- Predictive Insights (Machine Learning) ---
    st.markdown("---")
    st.header("📈 Advanced Predictive Insights (Forecasting)")
    st.markdown("Forecast future monthly sales trends using advanced Machine Learning ensemble & regression models.")
    
    if not df.empty and 'Order Date' in df.columns and 'Sales' in df.columns:
        timeseries_result = prepare_timeseries_data(df, lag_months=3)
            
        if timeseries_result is not None:
            monthly_sales_clean, raw_monthly_sales = timeseries_result
            raw_monthly_sales['Type'] = 'Historical'
            
            tab1, tab2 = st.tabs(["🎯 Single Model Forecast", "📊 Compare All Models"])
            
            # Available Models
            model_options = [
                'XGBoost', 
                'LightGBM', 
                'Random Forest', 
                'Gradient Boosting', 
                'Support Vector Regression (SVR)', 
                'ElasticNet (Linear)'
            ]
            
            with tab1:
                st.subheader("Select and Tune a Forecast")
                selected_model_name = st.selectbox("Select Forecasting Algorithm", options=model_options)
                
                with st.spinner(f'Training {selected_model_name}...'):
                    try:
                        model, train_metrics, test_metrics = train_model(monthly_sales_clean, model_name=selected_model_name, lag_months=3)
                        
                        if model is not None:
                            forecast_col1, forecast_col2 = st.columns([1, 3])
                            with forecast_col1:
                                st.metric(f"{selected_model_name} RMSE", f"${test_metrics['RMSE']:,.2f}")
                                st.metric(f"MAE", f"${test_metrics['MAE']:,.2f}")
                                st.metric(f"R² Score", f"{test_metrics['R2']:.4f}")
                                periods_to_predict = st.slider("Months to Predict", min_value=1, max_value=6, value=6, key="single_slider")
                                
                                future_sales = predict_future_sales(model, raw_monthly_sales, periods=periods_to_predict, lag_months=3)
                                
                                if future_sales is not None and not future_sales.empty:
                                    st.info(f"Forecast Period:\n**{future_sales['Order Date'].iloc[0].strftime('%b %Y')}** to **{future_sales['Order Date'].iloc[-1].strftime('%b %Y')}**")
                                    
                            with forecast_col2:
                                 future_sales['Model'] = selected_model_name
                                 
                                 fig_forecast, ax_forecast = plt.subplots(figsize=(10, 5))
                                 hist_data = raw_monthly_sales.copy()
                                 ax_forecast.plot(hist_data['Order Date'], hist_data['Sales'], label='Historical Sales', color='coral', marker='o')
                                 
                                 # Connect last historical to first prediction
                                 connected_pred = pd.concat([hist_data.iloc[[-1]][['Order Date', 'Sales']], future_sales[['Order Date', 'Sales']]])
                                 ax_forecast.plot(connected_pred['Order Date'], connected_pred['Sales'], label=f'Forecast ({selected_model_name})', color='blue', linestyle='--', marker='x')

                                 ax_forecast.set_title(f"Sales Forecast using {selected_model_name}")
                                 ax_forecast.legend()
                                 plt.xticks(rotation=45)
                                 st.pyplot(fig_forecast)
                    except ImportError as e:
                         st.error(f"Cannot use {selected_model_name}: {str(e)}")
                         
            with tab2:
                st.subheader("Algorithm Accuracy Comparison")
                st.markdown("Trains all available models simultaneously to compare their performance (RMSE) and predictions.")
                
                if st.button("Run Full Comparison"):
                    with st.spinner("Training all models. This may take a moment..."):
                        results = []
                        trained_models = {}
                        
                        # Train all models
                        for m_name in model_options:
                            try:
                                m, train_metrics, test_metrics = train_model(monthly_sales_clean, model_name=m_name, lag_months=3)
                                if m is not None:
                                    results.append({
                                        "Algorithm": m_name, 
                                        "Test RMSE": test_metrics['RMSE'], 
                                        "Test MAE": test_metrics['MAE'],
                                        "Test R²": test_metrics['R2']
                                    })
                                    trained_models[m_name] = m
                            except ImportError:
                                pass # Skip models not installed
                                
                        if not results:
                             st.warning("No models successfully trained.")
                        else:
                             # Display Metrics Table
                             comp_col1, comp_col2 = st.columns([1, 2])
                             
                             with comp_col1:
                                 results_df = pd.DataFrame(results).sort_values(by="Test RMSE")
                                 results_df['Test RMSE'] = results_df['Test RMSE'].apply(lambda x: f"${x:,.2f}")
                                 results_df['Test MAE'] = results_df['Test MAE'].apply(lambda x: f"${x:,.2f}")
                                 results_df['Test R²'] = results_df['Test R²'].apply(lambda x: f"{x:.4f}")
                                 st.dataframe(results_df, hide_index=True, use_container_width=True)
                                 st.caption("Lower Test RMSE is better.")
                                 
                             # Plot All Forecasts
                             with comp_col2:
                                 fig_comp, ax_comp = plt.subplots(figsize=(10, 6))
                                 hist_data = raw_monthly_sales.copy()
                                 ax_comp.plot(hist_data['Order Date'], hist_data['Sales'], label='Historical', color='black', linewidth=2)
                                 
                                 # Color map for diff lines
                                 colors = ['blue', 'green', 'red', 'purple', 'orange', 'cyan']
                                 
                                 for i, (m_name, model_obj) in enumerate(trained_models.items()):
                                     f_sales = predict_future_sales(model_obj, raw_monthly_sales, periods=6, lag_months=3)
                                     if f_sales is not None:
                                         connected = pd.concat([hist_data.iloc[[-1]][['Order Date', 'Sales']], f_sales[['Order Date', 'Sales']]])
                                         ax_comp.plot(connected['Order Date'], connected['Sales'], label=m_name, color=colors[i % len(colors)], linestyle='--', alpha=0.8)
                                         
                                 ax_comp.set_title("6-Month Forecast Comparison")
                                 ax_comp.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
                                 plt.xticks(rotation=45)
                                 plt.tight_layout()
                                 st.pyplot(fig_comp)
                                 
        else:
            st.warning("Could not group historical data by month. Insufficient volume for time-series.")
                
    # --- Customer Segmentation (Machine Learning) ---
    st.markdown("---")
    st.header("👥 Customer Segmentation (RFM + K-Means)")
    st.markdown("Group customers based on purchasing behavior using Recency, Frequency, and Monetary (RFM) analysis and K-Means clustering.")
    
    if not df.empty and 'Customer ID' in df.columns and 'Order Date' in df.columns and 'Sales' in df.columns:
        with st.spinner('Calculating RFM and clustering customers...'):
            rfm_df = calculate_rfm(df)
            
            if rfm_df is not None and not rfm_df.empty:
                # Fixed number of customer segments to 3
                n_clusters = 3
                segmented_rfm = perform_kmeans_clustering(rfm_df, n_clusters=n_clusters)
                
                if segmented_rfm is not None:
                    seg_col1, seg_col2 = st.columns([1, 2])
                    with seg_col1:
                        st.subheader("Segment Overview")
                        segment_counts = segmented_rfm['Segment'].value_counts().reset_index()
                        segment_counts.columns = ['Segment', 'Customer Count']
                        segment_monetary = segmented_rfm.groupby('Segment')['Monetary'].mean().reset_index()
                        overview_df = pd.merge(segment_counts, segment_monetary, on='Segment')
                        overview_df.rename(columns={'Monetary': 'Avg Spend ($)'}, inplace=True)
                        overview_df['Avg Spend ($)'] = overview_df['Avg Spend ($)'].apply(lambda x: f"${x:,.2f}")
                        st.dataframe(overview_df, hide_index=True)
                        st.info("💡 **Recency**: Days since last purchase.\n**Frequency**: Total number of purchases.\n**Monetary**: Total money spent.")
                    
                    with seg_col2:
                         st.subheader("3D Cluster Visualization")
                         fig_3d = px.scatter_3d(
                             segmented_rfm, x='Recency', y='Frequency', z='Monetary',
                             color='Segment', hover_data=['Customer ID'], opacity=0.7,
                             title=f"Customer Segments (K={n_clusters})",
                             color_discrete_sequence=px.colors.qualitative.Vivid
                         )
                         fig_3d.update_layout(margin=dict(l=0, r=0, b=0, t=30))
                         st.plotly_chart(fig_3d, use_container_width=True)
                else:
                    st.warning("Failed to perform clustering.")
            else:
                st.warning("Failed to calculate RFM scores.")
    else:
        st.warning("Customer Segmentation requires 'Customer ID', 'Order Date', and 'Sales' columns.")

    st.markdown("<br><br>", unsafe_allow_html=True)
        
if __name__ == "__main__":
    main()
