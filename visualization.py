import plotly.graph_objects as go
from plotly.subplots import make_subplots

def plot_sensor_data(df):
    """
    Creates interactive plots for Temperature, Vibration, and Current using Plotly.
    Highlights ground truth faults and predicted faults.
    """
    
    fig = make_subplots(rows=3, cols=1, 
                        shared_xaxes=True, 
                        vertical_spacing=0.05,
                        subplot_titles=("Temperature (°C)", "Vibration", "Current (A)"))

    # 1. Temperature Plot
    fig.add_trace(go.Scatter(x=df['Time'], y=df['Temperature'], mode='lines', name='Temperature', line=dict(color='blue')), row=1, col=1)
    
    # 2. Vibration Plot
    fig.add_trace(go.Scatter(x=df['Time'], y=df['Vibration'], mode='lines', name='Vibration', line=dict(color='green')), row=2, col=1)
    
    # 3. Current Plot
    fig.add_trace(go.Scatter(x=df['Time'], y=df['Current'], mode='lines', name='Current', line=dict(color='orange')), row=3, col=1)

    # Add highlights for Actual Faults (Ground Truth)
    # We find continuous regions of faults to draw shaded boxes
    fault_indices = df.index[df['Fault_Label'] == 1].tolist()
    
    if fault_indices:
        # Group contiguous indices
        groups = []
        current_group = [fault_indices[0]]
        for i in range(1, len(fault_indices)):
            if fault_indices[i] == fault_indices[i-1] + 1:
                current_group.append(fault_indices[i])
            else:
                groups.append(current_group)
                current_group = [fault_indices[i]]
        groups.append(current_group)
        
        for group in groups:
            start_time = df.loc[group[0], 'Time']
            end_time = df.loc[group[-1], 'Time']
            f_type = df.loc[group[0], 'Fault_Type']
            
            # Add vertical shaded regions for actual faults across all subplots
            for row in [1, 2, 3]:
                fig.add_vrect(
                    x0=start_time, x1=end_time,
                    fillcolor="red", opacity=0.2,
                    layer="below", line_width=0,
                    annotation_text=f"Actual: {f_type}" if row == 1 else "", 
                    annotation_position="top left",
                    row=row, col=1
                )

    # Highlight Detected Faults (Predictions)
    if 'Prediction' in df.columns:
        pred_indices = df.index[df['Prediction'] == 1].tolist()
        if pred_indices:
             pred_times = df.loc[pred_indices, 'Time']
             # Add markers for predictions
             fig.add_trace(go.Scatter(x=pred_times, y=df.loc[pred_indices, 'Temperature'], mode='markers', name='Detected Fault', marker=dict(color='red', symbol='x', size=8)), row=1, col=1)
             fig.add_trace(go.Scatter(x=pred_times, y=df.loc[pred_indices, 'Vibration'], mode='markers', name='Detected Fault', showlegend=False, marker=dict(color='red', symbol='x', size=8)), row=2, col=1)
             fig.add_trace(go.Scatter(x=pred_times, y=df.loc[pred_indices, 'Current'], mode='markers', name='Detected Fault', showlegend=False, marker=dict(color='red', symbol='x', size=8)), row=3, col=1)

    fig.update_layout(height=800, title_text="Equipment Sensor Data & Fault Detection", showlegend=True)
    
    return fig
