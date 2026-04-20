import numpy as np
import pandas as pd

def generate_normal_data(n_samples=500):
    """
    Generates simulated normal operation data for industrial equipment.
    Includes Temperature, Vibration, and Current with realistic patterns.
    """
    np.random.seed(42) # For reproducibility
    
    # Time array
    time = pd.date_range(start='2024-01-01', periods=n_samples, freq='1min')
    
    # Temperature: Normal 45-60°C
    # Base temperature around 50, with slight Gaussian noise and a very slow trend
    base_temp = 50 + np.sin(np.linspace(0, 10, n_samples)) * 2 
    temp = base_temp + np.random.normal(0, 1.5, n_samples)
    temp = np.clip(temp, 45, 60)
    
    # Vibration: Normal 4-6 units
    # Periodic sinusoidal vibration with some noise
    base_vib = 5 + np.sin(np.linspace(0, 50, n_samples)) * 0.5
    vib = base_vib + np.random.normal(0, 0.2, n_samples)
    vib = np.clip(vib, 4, 6)
    
    # Current: Normal 8-12 A
    # Relatively stable with minor fluctuations
    current = 10 + np.random.normal(0, 0.8, n_samples)
    current = np.clip(current, 8, 12)
    
    # Create DataFrame
    df = pd.DataFrame({
        'Time': time,
        'Temperature': temp,
        'Vibration': vib,
        'Current': current,
        'Fault_Label': 0, # 0 = Normal
        'Fault_Type': 'None'
    })
    
    return df

def inject_faults(df, num_faults=5, fault_duration=10):
    """
    Injects realistic faults into the simulated data at random intervals.
    Fault Types:
    1. Bearing fault: Increased vibration.
    2. Overheating: Rising temperature trend.
    3. Electrical fault: Irregular current spikes.
    """
    np.random.seed(42)
    df_faulty = df.copy()
    n_samples = len(df)
    
    fault_types = ['Bearing', 'Overheating', 'Electrical']
    
    # Adjust parameters for small datasets
    if fault_duration >= n_samples:
        fault_duration = max(1, n_samples // 2)
        
    max_possible_faults = max(0, n_samples // (fault_duration + 2))
    num_faults = min(num_faults, max_possible_faults)
    
    start_range_min = min(20, n_samples // 4)
    start_range_max = n_samples - fault_duration
    
    if start_range_min >= start_range_max:
        start_range_min = 0
        
    # Randomly select start indices for faults
    if num_faults > 0 and start_range_max > start_range_min:
        try:
            fault_starts = np.random.choice(range(start_range_min, start_range_max), size=num_faults, replace=False)
        except ValueError:
            fault_starts = []
    else:
        fault_starts = []
    
    for start in fault_starts:
        end = start + fault_duration
        f_type = np.random.choice(fault_types)
        
        # Mark as fault
        df_faulty.loc[start:end, 'Fault_Label'] = 1
        df_faulty.loc[start:end, 'Fault_Type'] = f_type
        
        # Inject specific patterns
        if f_type == 'Bearing':
            # Increase vibration by 3-5 units
            df_faulty.loc[start:end, 'Vibration'] += np.random.uniform(3, 5, fault_duration + 1)
            
        elif f_type == 'Overheating':
            # Create a rising temperature trend
            trend = np.linspace(2, 15, fault_duration + 1)
            df_faulty.loc[start:end, 'Temperature'] += trend
            
        elif f_type == 'Electrical':
            # Random high current spikes
            spikes = np.random.uniform(5, 10, fault_duration + 1)
            # Only apply spikes intermittently within the duration
            mask = np.random.choice([0, 1], size=fault_duration + 1, p=[0.3, 0.7])
            df_faulty.loc[start:end, 'Current'] += (spikes * mask)

    return df_faulty
