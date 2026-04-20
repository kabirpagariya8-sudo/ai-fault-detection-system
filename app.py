import streamlit as st
import pandas as pd
from simulation import generate_normal_data, inject_faults
from features import engineer_features
from models import train_isolation_forest, predict_faults, evaluate_performance
from visualization import plot_sensor_data

# Set page config
st.set_page_config(page_title="AI-Based Fault Detection System", layout="wide")

# Hide Deploy Button
st.markdown("""
    <style>
    .stDeployButton {display:none;}
    </style>
""", unsafe_allow_html=True)

st.title("🔌 AI-Based Fault Detection System")
st.markdown("""
This dashboard simulates industrial equipment sensor data (Temperature, Vibration, Current) and uses Machine Learning to detect early-stage faults.
""")

# Sidebar controls
st.sidebar.header("Simulation Settings")
n_samples = st.sidebar.slider("Number of Data Points", min_value=5, max_value=2000, value=500, step=5)
num_faults = st.sidebar.slider("Number of Faults to Inject", min_value=1, max_value=20, value=5, step=1)
st.sidebar.markdown("**ML Model:** Isolation Forest")
contamination = st.sidebar.slider("Model Contamination (Expected Outlier %)", min_value=0.01, max_value=0.2, value=0.05, step=0.01)

if st.sidebar.button("Run Simulation", type="primary"):
    with st.spinner("Generating simulated data..."):
        # 1. Data Simulation
        df_normal = generate_normal_data(n_samples=n_samples)
        df_faulty = inject_faults(df_normal, num_faults=num_faults)
        
        # 2. Feature Engineering
        df_features = engineer_features(df_faulty)
        
        # 3. Model Training (Train on normal data features)
        df_normal_features = engineer_features(df_normal)
        
    with st.spinner("Training Isolation Forest..."):
        model = train_isolation_forest(df_normal_features, contamination=contamination)
            
    with st.spinner("Predicting Faults..."):
        # Predict on the full dataset (with faults)
        df_results = predict_faults(model, df_features)
        
        # Evaluate Performance
        metrics = evaluate_performance(df_results)
        
    # Display Metrics
    st.subheader("Performance Evaluation")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Data Points", metrics['Total_Data_Points'])
    col2.metric("Total Actual Faults", metrics['Total_Actual_Faults'])
    col3.metric("Total Detected Faults", metrics['Total_Detected_Faults'])
    col4.metric("Accuracy", f"{metrics['Accuracy']:.2%}")
    
    # Visualization
    st.subheader("Real-Time Sensor Data Visualization")
    fig = plot_sensor_data(df_results)
    st.plotly_chart(fig, use_container_width=True)
    
    # Data View
    with st.expander("View Raw Data & Engineered Features"):
        st.dataframe(df_results)
        
else:
    st.info("👈 Configure simulation settings in the sidebar and click 'Run Simulation' to start.")
