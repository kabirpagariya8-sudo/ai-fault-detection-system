import pandas as pd

def engineer_features(df):
    """
    Adds derived features to the dataset to help the ML model
    detect anomalies more effectively.
    """
    df_feat = df.copy()
    
    # Define window size for rolling statistics
    # 5 minutes window since data is frequency='1min' (1 minute)
    window_size = 5 
    
    # 1. Rolling Mean (Smoothing)
    df_feat['Temp_Rolling_Mean'] = df_feat['Temperature'].rolling(window=window_size, min_periods=1).mean()
    df_feat['Vib_Rolling_Mean'] = df_feat['Vibration'].rolling(window=window_size, min_periods=1).mean()
    df_feat['Curr_Rolling_Mean'] = df_feat['Current'].rolling(window=window_size, min_periods=1).mean()
    
    # 2. Standard Deviation (Volatility/Noise measure)
    df_feat['Temp_Std_Dev'] = df_feat['Temperature'].rolling(window=window_size, min_periods=1).std().fillna(0)
    df_feat['Vib_Std_Dev'] = df_feat['Vibration'].rolling(window=window_size, min_periods=1).std().fillna(0)
    df_feat['Curr_Std_Dev'] = df_feat['Current'].rolling(window=window_size, min_periods=1).std().fillna(0)
    
    # 3. Rate of Change (Delta values)
    # How much did the value change from the previous reading?
    df_feat['Temp_ROC'] = df_feat['Temperature'].diff().fillna(0)
    df_feat['Vib_ROC'] = df_feat['Vibration'].diff().fillna(0)
    df_feat['Curr_ROC'] = df_feat['Current'].diff().fillna(0)
    
    return df_feat
