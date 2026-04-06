# Complete Customer Segmentation Project with Streamlit and K-means
# File: customer_segmentation_app.py

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Customer Segmentation System",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        padding: 0.5rem;
    }
    .info-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Function to generate synthetic customer data
def generate_customer_data(n_customers=1000, random_state=42):
    """
    Generate synthetic customer data for segmentation
    
    Parameters:
    - n_customers: Number of customers to generate
    - random_state: Random seed for reproducibility
    
    Returns:
    - DataFrame with customer data
    """
    np.random.seed(random_state)
    
    # Customer IDs
    customer_ids = [f"CUST_{i:04d}" for i in range(1, n_customers + 1)]
    
    # Generate features for different customer segments
    
    # Segment 1: High-value customers (20% of data)
    n_high_value = int(n_customers * 0.2)
    high_value_data = {
        'annual_income': np.random.normal(120000, 25000, n_high_value),
        'spending_score': np.random.normal(85, 10, n_high_value),
        'purchase_frequency': np.random.normal(45, 8, n_high_value),
        'avg_order_value': np.random.normal(250, 50, n_high_value),
        'customer_lifetime': np.random.normal(36, 12, n_high_value),
        'returns_rate': np.random.normal(0.05, 0.02, n_high_value)
    }
    
    # Segment 2: Medium-value customers (40% of data)
    n_medium_value = int(n_customers * 0.4)
    medium_value_data = {
        'annual_income': np.random.normal(65000, 15000, n_medium_value),
        'spending_score': np.random.normal(55, 12, n_medium_value),
        'purchase_frequency': np.random.normal(25, 7, n_medium_value),
        'avg_order_value': np.random.normal(120, 35, n_medium_value),
        'customer_lifetime': np.random.normal(24, 8, n_medium_value),
        'returns_rate': np.random.normal(0.12, 0.04, n_medium_value)
    }
    
    # Segment 3: Low-value customers (30% of data)
    n_low_value = n_customers - n_high_value - n_medium_value
    low_value_data = {
        'annual_income': np.random.normal(35000, 10000, n_low_value),
        'spending_score': np.random.normal(30, 10, n_low_value),
        'purchase_frequency': np.random.normal(10, 5, n_low_value),
        'avg_order_value': np.random.normal(50, 20, n_low_value),
        'customer_lifetime': np.random.normal(12, 6, n_low_value),
        'returns_rate': np.random.normal(0.25, 0.08, n_low_value)
    }
    
    # Segment 4: Bargain hunters (10% of data)
    n_bargain = n_customers - n_high_value - n_medium_value - n_low_value
    if n_bargain > 0:
        bargain_data = {
            'annual_income': np.random.normal(55000, 18000, n_bargain),
            'spending_score': np.random.normal(70, 15, n_bargain),
            'purchase_frequency': np.random.normal(35, 10, n_bargain),
            'avg_order_value': np.random.normal(80, 25, n_bargain),
            'customer_lifetime': np.random.normal(18, 7, n_bargain),
            'returns_rate': np.random.normal(0.15, 0.05, n_bargain)
        }
        
        # Combine all segments
        annual_income = np.concatenate([high_value_data['annual_income'], 
                                       medium_value_data['annual_income'],
                                       low_value_data['annual_income'],
                                       bargain_data['annual_income']])
        spending_score = np.concatenate([high_value_data['spending_score'],
                                        medium_value_data['spending_score'],
                                        low_value_data['spending_score'],
                                        bargain_data['spending_score']])
        purchase_frequency = np.concatenate([high_value_data['purchase_frequency'],
                                            medium_value_data['purchase_frequency'],
                                            low_value_data['purchase_frequency'],
                                            bargain_data['purchase_frequency']])
        avg_order_value = np.concatenate([high_value_data['avg_order_value'],
                                         medium_value_data['avg_order_value'],
                                         low_value_data['avg_order_value'],
                                         bargain_data['avg_order_value']])
        customer_lifetime = np.concatenate([high_value_data['customer_lifetime'],
                                           medium_value_data['customer_lifetime'],
                                           low_value_data['customer_lifetime'],
                                           bargain_data['customer_lifetime']])
        returns_rate = np.concatenate([high_value_data['returns_rate'],
                                      medium_value_data['returns_rate'],
                                      low_value_data['returns_rate'],
                                      bargain_data['returns_rate']])
    else:
        # Combine all segments
        annual_income = np.concatenate([high_value_data['annual_income'], 
                                       medium_value_data['annual_income'],
                                       low_value_data['annual_income']])
        spending_score = np.concatenate([high_value_data['spending_score'],
                                        medium_value_data['spending_score'],
                                        low_value_data['spending_score']])
        purchase_frequency = np.concatenate([high_value_data['purchase_frequency'],
                                            medium_value_data['purchase_frequency'],
                                            low_value_data['purchase_frequency']])
        avg_order_value = np.concatenate([high_value_data['avg_order_value'],
                                         medium_value_data['avg_order_value'],
                                         low_value_data['avg_order_value']])
        customer_lifetime = np.concatenate([high_value_data['customer_lifetime'],
                                           medium_value_data['customer_lifetime'],
                                           low_value_data['customer_lifetime']])
        returns_rate = np.concatenate([high_value_data['returns_rate'],
                                      medium_value_data['returns_rate'],
                                      low_value_data['returns_rate']])
    
    # Ensure all arrays have the same length
    annual_income = annual_income[:n_customers]
    spending_score = spending_score[:n_customers]
    purchase_frequency = purchase_frequency[:n_customers]
    avg_order_value = avg_order_value[:n_customers]
    customer_lifetime = customer_lifetime[:n_customers]
    returns_rate = returns_rate[:n_customers]
    
    # Create additional features
    total_spent = purchase_frequency * avg_order_value
    monthly_spending = total_spent / customer_lifetime.clip(min=1)
    loyalty_score = (purchase_frequency / 50 * 100).clip(0, 100)
    
    # Generate customer acquisition dates
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365*3)
    acquisition_dates = [start_date + timedelta(days=np.random.randint(0, 1095)) 
                        for _ in range(n_customers)]
    
    # Create DataFrame
    df = pd.DataFrame({
        'customer_id': customer_ids,
        'annual_income': np.abs(annual_income),
        'spending_score': np.clip(spending_score, 0, 100),
        'purchase_frequency': np.clip(purchase_frequency, 1, 100),
        'avg_order_value': np.abs(avg_order_value),
        'customer_lifetime_months': np.clip(customer_lifetime, 1, 60),
        'returns_rate': np.clip(returns_rate, 0, 0.5),
        'total_spent': total_spent,
        'monthly_spending': monthly_spending,
        'loyalty_score': loyalty_score,
        'acquisition_date': acquisition_dates
    })
    
    # Add some noise to make data more realistic
    df['spending_score'] = df['spending_score'] + np.random.normal(0, 5, n_customers)
    df['spending_score'] = df['spending_score'].clip(0, 100)
    
    return df

# Function to perform K-means clustering
def perform_kmeans_clustering(df, features, n_clusters=4, random_state=42):
    """
    Perform K-means clustering on the data
    
    Parameters:
    - df: DataFrame with customer data
    - features: List of feature columns to use for clustering
    - n_clusters: Number of clusters
    - random_state: Random seed
    
    Returns:
    - df with cluster labels, scaler, kmeans model
    """
    # Extract features for clustering
    X = df[features].copy()
    
    # Handle any missing values
    X = X.fillna(X.mean())
    
    # Standardize the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Apply K-means
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    
    # Add cluster labels to dataframe
    df_with_clusters = df.copy()
    df_with_clusters['cluster'] = clusters
    
    return df_with_clusters, scaler, kmeans, X_scaled

# Function to determine optimal number of clusters using elbow method
def elbow_method(X_scaled, max_clusters=10):
    """Calculate inertia for different number of clusters"""
    inertias = []
    K = range(1, max_clusters + 1)
    for k in K:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        inertias.append(kmeans.inertia_)
    return K, inertias

# Function to interpret clusters
def interpret_clusters(df_with_clusters, features):
    """Generate interpretation for each cluster"""
    cluster_stats = df_with_clusters.groupby('cluster')[features].mean()
    
    interpretations = {}
    for cluster in cluster_stats.index:
        stats = cluster_stats.loc[cluster]
        
        # Determine cluster type based on features
        if stats['annual_income'] > 80000 and stats['spending_score'] > 70:
            cluster_type = "💎 VIP Customers"
            description = "High income, high spending - your most valuable customers"
        elif stats['annual_income'] > 80000 and stats['spending_score'] <= 70:
            cluster_type = "💰 High Income, Careful Spenders"
            description = "Have money but spend selectively - potential for upselling"
        elif stats['annual_income'] <= 80000 and stats['spending_score'] > 70:
            cluster_type = "🎯 Enthusiastic Spenders"
            description = "Moderate income but high engagement - great brand advocates"
        elif stats['purchase_frequency'] > 30 and stats['avg_order_value'] < 150:
            cluster_type = "🛍️ Frequent Shoppers"
            description = "Shop often with moderate basket size - good for promotions"
        elif stats['customer_lifetime_months'] > 30 and stats['loyalty_score'] > 60:
            cluster_type = "⭐ Loyal Customers"
            description = "Long-term customers with high loyalty - retention priority"
        elif stats['returns_rate'] > 0.2:
            cluster_type = "⚠️ High Return Rate"
            description = "Frequently return products - needs attention"
        elif stats['total_spent'] < 5000:
            cluster_type = "🌱 New/Low Value Customers"
            description = "Low engagement - opportunity for growth"
        else:
            cluster_type = f"📊 Segment {cluster}"
            description = "Regular customers with balanced behavior"
            
        interpretations[cluster] = {
            'type': cluster_type,
            'description': description,
            'stats': stats.to_dict()
        }
    
    return interpretations

# Main Streamlit App
def main():
    # Header
    st.markdown('<div class="main-header">🎯 Customer Segmentation System</div>', 
                unsafe_allow_html=True)
    st.markdown('<div class="info-box">Using K-means Clustering for Intelligent Customer Analysis</div>', 
                unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("## 🎮 Controls")
        
        # Data generation parameters
        st.markdown("### 📊 Data Parameters")
        n_customers = st.slider("Number of Customers", 500, 5000, 1000, step=500)
        random_seed = st.number_input("Random Seed", 1, 100, 42)
        
        # Generate data button
        if st.button("🔄 Generate New Customer Data", use_container_width=True):
            with st.spinner("Generating customer data..."):
                df = generate_customer_data(n_customers, random_seed)
                st.session_state['customer_data'] = df
                st.success(f"✅ Generated {n_customers} customer records!")
        
        # Clustering parameters
        st.markdown("### 🎯 Clustering Parameters")
        features_for_clustering = st.multiselect(
            "Select Features for Clustering",
            ['annual_income', 'spending_score', 'purchase_frequency', 
             'avg_order_value', 'customer_lifetime_months', 'returns_rate',
             'total_spent', 'monthly_spending', 'loyalty_score'],
            default=['annual_income', 'spending_score', 'purchase_frequency', 'avg_order_value']
        )
        
        n_clusters = st.slider("Number of Clusters (K)", 2, 8, 4)
        
        # Perform clustering button
        if st.button("🎯 Perform K-means Clustering", use_container_width=True):
            if 'customer_data' not in st.session_state:
                st.warning("Please generate customer data first!")
            elif not features_for_clustering:
                st.warning("Please select at least one feature for clustering!")
            else:
                with st.spinner("Performing K-means clustering..."):
                    df_clustered, scaler, kmeans, X_scaled = perform_kmeans_clustering(
                        st.session_state['customer_data'], 
                        features_for_clustering, 
                        n_clusters
                    )
                    st.session_state['clustered_data'] = df_clustered
                    st.session_state['kmeans_model'] = kmeans
                    st.session_state['scaler'] = scaler
                    st.session_state['X_scaled'] = X_scaled
                    st.session_state['features_used'] = features_for_clustering
                    st.success(f"✅ Clustering completed with {n_clusters} clusters!")
    
    # Main content area
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Data Overview", 
        "🔍 Cluster Analysis", 
        "📈 Visualizations", 
        "🎯 Customer Segments",
        "📥 Export Data"
    ])
    
    with tab1:
        st.markdown('<div class="sub-header">📊 Customer Data Overview</div>', 
                   unsafe_allow_html=True)
        
        if 'customer_data' in st.session_state:
            df = st.session_state['customer_data']
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Customers", f"{len(df):,}")
            with col2:
                st.metric("Average Annual Income", f"${df['annual_income'].mean():,.0f}")
            with col3:
                st.metric("Average Spending Score", f"{df['spending_score'].mean():.1f}/100")
            with col4:
                st.metric("Total Revenue", f"${df['total_spent'].sum():,.0f}")
            
            st.markdown("### Sample Customer Data")
            st.dataframe(df.head(10), use_container_width=True)
            
            st.markdown("### Data Statistics")
            st.dataframe(df.describe(), use_container_width=True)
            
            # Missing values
            st.markdown("### Data Quality")
            missing_values = df.isnull().sum()
            if missing_values.sum() > 0:
                st.warning(f"Found {missing_values.sum()} missing values")
                st.dataframe(missing_values[missing_values > 0])
            else:
                st.success("No missing values found in the dataset!")
        else:
            st.info("👈 Please generate customer data using the sidebar controls")
    
    with tab2:
        st.markdown('<div class="sub-header">🔍 Cluster Analysis</div>', 
                   unsafe_allow_html=True)
        
        if 'clustered_data' in st.session_state:
            df_clustered = st.session_state['clustered_data']
            features_used = st.session_state['features_used']
            
            # Cluster distribution
            st.markdown("### Cluster Distribution")
            cluster_counts = df_clustered['cluster'].value_counts().sort_index()
            
            col1, col2 = st.columns(2)
            with col1:
                fig, ax = plt.subplots(figsize=(8, 6))
                cluster_counts.plot(kind='bar', ax=ax, color='skyblue')
                ax.set_title('Number of Customers per Cluster')
                ax.set_xlabel('Cluster')
                ax.set_ylabel('Count')
                st.pyplot(fig)
            
            with col2:
                fig, ax = plt.subplots(figsize=(8, 6))
                cluster_counts.plot(kind='pie', autopct='%1.1f%%', ax=ax)
                ax.set_title('Customer Distribution by Cluster')
                st.pyplot(fig)
            
            # Silhouette Score
            if 'X_scaled' in st.session_state:
                silhouette_avg = silhouette_score(
                    st.session_state['X_scaled'], 
                    df_clustered['cluster']
                )
                st.metric("Silhouette Score", f"{silhouette_avg:.3f}", 
                         help="Measures cluster quality (higher is better, range: -1 to 1)")
            
            # Cluster profiles
            st.markdown("### Cluster Profiles")
            cluster_profiles = df_clustered.groupby('cluster')[features_used].mean()
            st.dataframe(cluster_profiles.style.background_gradient(cmap='Blues'), 
                        use_container_width=True)
            
            # Elbow method
            st.markdown("### Elbow Method for Optimal K")
            if st.button("Show Elbow Curve"):
                if 'X_scaled' in st.session_state:
                    K, inertias = elbow_method(st.session_state['X_scaled'])
                    fig, ax = plt.subplots(figsize=(10, 6))
                    ax.plot(K, inertias, 'bo-')
                    ax.set_xlabel('Number of Clusters (K)')
                    ax.set_ylabel('Inertia')
                    ax.set_title('Elbow Method for Optimal K')
                    ax.grid(True)
                    st.pyplot(fig)
        else:
            st.info("👈 Please perform clustering first")
    
    with tab3:
        st.markdown('<div class="sub-header">📈 Visualizations</div>', 
                   unsafe_allow_html=True)
        
        if 'clustered_data' in st.session_state:
            df_clustered = st.session_state['clustered_data']
            
            # 2D Scatter Plot using PCA
            st.markdown("### 2D Cluster Visualization (PCA)")
            if st.button("Generate PCA Visualization"):
                pca = PCA(n_components=2)
                X_pca = pca.fit_transform(st.session_state['X_scaled'])
                
                fig = go.Figure()
                for cluster in df_clustered['cluster'].unique():
                    cluster_mask = df_clustered['cluster'] == cluster
                    fig.add_trace(go.Scatter(
                        x=X_pca[cluster_mask, 0],
                        y=X_pca[cluster_mask, 1],
                        mode='markers',
                        name=f'Cluster {cluster}',
                        marker=dict(size=8)
                    ))
                
                fig.update_layout(
                    title='Customer Segments in 2D Space',
                    xaxis_title='First Principal Component',
                    yaxis_title='Second Principal Component',
                    height=600
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Feature correlations
            st.markdown("### Feature Correlations")
            selected_features = st.multiselect(
                "Select features to visualize",
                df_clustered.select_dtypes(include=[np.number]).columns.tolist(),
                default=['annual_income', 'spending_score', 'total_spent']
            )
            
            if selected_features:
                fig = px.scatter_matrix(
                    df_clustered,
                    dimensions=selected_features,
                    color='cluster',
                    title='Feature Relationships by Cluster',
                    height=800
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Box plots by cluster
            st.markdown("### Feature Distribution by Cluster")
            feature_for_box = st.selectbox(
                "Select feature for box plot",
                df_clustered.select_dtypes(include=[np.number]).columns.tolist()
            )
            
            if feature_for_box:
                fig = px.box(
                    df_clustered,
                    x='cluster',
                    y=feature_for_box,
                    color='cluster',
                    title=f'{feature_for_box} Distribution by Cluster'
                )
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("👈 Please perform clustering first")
    
    with tab4:
        st.markdown('<div class="sub-header">🎯 Customer Segments Interpretation</div>', 
                   unsafe_allow_html=True)
        
        if 'clustered_data' in st.session_state:
            df_clustered = st.session_state['clustered_data']
            features_used = st.session_state['features_used']
            
            interpretations = interpret_clusters(df_clustered, features_used)
            
            for cluster, info in interpretations.items():
                with st.expander(f"Cluster {cluster}: {info['type']}"):
                    st.markdown(f"**Description:** {info['description']}")
                    st.markdown("**Key Metrics:**")
                    
                    # Display key metrics in columns
                    metrics_df = pd.DataFrame([info['stats']]).T
                    metrics_df.columns = ['Value']
                    st.dataframe(metrics_df, use_container_width=True)
                    
                    # Recommendations based on cluster type
                    st.markdown("**Recommendations:**")
                    if "VIP" in info['type']:
                        st.write("• Offer exclusive loyalty programs and premium services")
                        st.write("• Provide personalized concierge support")
                        st.write("• Send early access to new products")
                    elif "High Income" in info['type']:
                        st.write("• Target with premium product recommendations")
                        st.write("• Offer bundle deals to increase spending")
                        st.write("• Highlight quality and exclusivity")
                    elif "Enthusiastic" in info['type']:
                        st.write("• Leverage for social proof and testimonials")
                        st.write("• Offer referral programs")
                        st.write("• Engage with gamification")
                    elif "Frequent" in info['type']:
                        st.write("• Implement subscription programs")
                        st.write("• Offer loyalty points for frequent purchases")
                        st.write("• Create flash sales for repeat engagement")
                    elif "Loyal" in info['type']:
                        st.write("• Prioritize retention strategies")
                        st.write("• Offer anniversary rewards")
                        st.write("• Request feedback for improvements")
                    elif "Return" in info['type']:
                        st.write("• Investigate product quality issues")
                        st.write("• Improve product descriptions")
                        st.write("• Offer virtual try-on or better sizing guides")
                    else:
                        st.write("• Implement welcome campaigns")
                        st.write("• Offer first-purchase incentives")
                        st.write("• Educate about product value")
        else:
            st.info("👈 Please perform clustering first")
    
    with tab5:
        st.markdown('<div class="sub-header">📥 Export Data</div>', 
                   unsafe_allow_html=True)
        
        if 'clustered_data' in st.session_state:
            df_export = st.session_state['clustered_data']
            
            st.markdown("### Export Options")
            
            # File format selection
            export_format = st.radio("Select export format", ["CSV", "Excel", "JSON"])
            
            # Download button
            if export_format == "CSV":
                csv = df_export.to_csv(index=False)
                st.download_button(
                    label="📥 Download as CSV",
                    data=csv,
                    file_name=f"customer_segments_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            elif export_format == "Excel":
                # Create Excel file in memory
                from io import BytesIO
                output = BytesIO()
                with pd.ExcelWriter(output, engine='openpyxl') as writer:
                    df_export.to_excel(writer, index=False, sheet_name='Customer_Segments')
                excel_data = output.getvalue()
                st.download_button(
                    label="📥 Download as Excel",
                    data=excel_data,
                    file_name=f"customer_segments_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True
                )
            else:
                json_data = df_export.to_json(orient='records', date_format='iso')
                st.download_button(
                    label="📥 Download as JSON",
                    data=json_data,
                    file_name=f"customer_segments_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    use_container_width=True
                )
            
            # Summary statistics
            st.markdown("### Export Summary")
            st.write(f"Total records to export: {len(df_export):,}")
            st.write(f"Number of clusters: {df_export['cluster'].nunique()}")
            
            # Preview of export data
            st.markdown("### Preview of Export Data")
            st.dataframe(df_export.head(10), use_container_width=True)
        else:
            st.info("👈 Please generate data and perform clustering first")

if __name__ == "__main__":
    main()