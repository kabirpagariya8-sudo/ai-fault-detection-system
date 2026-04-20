from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, precision_score, recall_score
import pandas as pd

def train_isolation_forest(df_train, contamination=0.05):
    """
    Trains an Isolation Forest model on the provided training data.
    Assumes df_train contains only normal data.
    """
    # Select features for training (excluding Time, Labels, etc.)
    feature_cols = [col for col in df_train.columns if col not in ['Time', 'Fault_Label', 'Fault_Type']]
    X_train = df_train[feature_cols]
    
    # Initialize and train Isolation Forest
    model = IsolationForest(n_estimators=100, contamination=contamination, random_state=42)
    model.fit(X_train)
    
    return model

def predict_faults(model, df_test):
    """
    Predicts faults using the trained model.
    """
    df_results = df_test.copy()
    feature_cols = [col for col in df_test.columns if col not in ['Time', 'Fault_Label', 'Fault_Type', 'Prediction', 'Anomaly_Score']]
    X_test = df_test[feature_cols]
    
    if isinstance(model, IsolationForest):
        # Isolation Forest returns 1 for normal, -1 for anomaly
        predictions = model.predict(X_test)
        # Convert to 0 for normal, 1 for anomaly to match our labels
        df_results['Prediction'] = [1 if x == -1 else 0 for x in predictions]
        
        # Get anomaly scores (lower is more anomalous)
        df_results['Anomaly_Score'] = model.decision_function(X_test)
        
    return df_results

def evaluate_performance(df_results):
    """
    Evaluates model performance against ground truth labels.
    """
    y_true = df_results['Fault_Label']
    y_pred = df_results['Prediction']
    
    metrics = {
        'Total_Data_Points': len(y_true),
        'Total_Actual_Faults': sum(y_true),
        'Total_Detected_Faults': sum(y_pred),
        'True_Positives': sum((y_true == 1) & (y_pred == 1)),
        'False_Positives': sum((y_true == 0) & (y_pred == 1)),
        'Accuracy': accuracy_score(y_true, y_pred),
        'Detection_Rate': recall_score(y_true, y_pred, zero_division=0) # Recall
    }
    
    return metrics
