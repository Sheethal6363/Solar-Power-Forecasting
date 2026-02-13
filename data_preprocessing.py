import pandas as pd
import numpy as np
import datetime

def load_and_preprocess_data():
    print("Loading data...")
    # Load Generation Data
    gen_df = pd.read_csv('Plant_1_Generation_Data.csv')
    
    # Load Air Quality Data
    # 'Air quality information.xlsx' might have multiple sheets or specific formatting
    try:
        air_df = pd.read_excel('Air quality information.xlsx')
    except Exception as e:
        print(f"Error loading Excel file: {e}")
        return None

    print("Data loaded successfully.")
    
    # --- Preprocess Generation Data ---
    # DATE_TIME format in CSV: '15-05-2020 00:00' (dd-mm-yyyy hh:mm)
    gen_df['DATE_TIME'] = pd.to_datetime(gen_df['DATE_TIME'], format='%d-%m-%Y %H:%M')
    
    # Aggregate generation data by timestamp (since there are multiple inverters)
    # We want to predict total generation or average generation per timestamp?
    # Usually forecasting is for the whole plant, so let's normalize. 
    # Or we can keep it at inverter level if we merge weather data to each inverter row.
    # For now, let's keep it at inverter level to have more data points, 
    # as weather is the same for all inverters at a given time.
    
    # --- Preprocess Air Quality Data ---
    # The air quality file usually has 'Date' and 'Time' columns. 
    # 'Time' column in some datasets (like UCI Air Quality) might be in a weird format (e.g., '18.00.00').
    # Let's inspect the first few rows structure based on previous tool output or standard behavior.
    
    # Convert 'Date' and 'Time' to string and combine
    # Assuming 'Date' is datetime object and 'Time' is object or time object
    
    # Helper to clean time if it's a string "HH.MM.SS"
    def clean_time(t):
        if isinstance(t, str):
            return t.replace('.', ':')
        return t

    air_df['Time'] = air_df['Time'].apply(clean_time)
    
    # If 'Date' is already datetime, we can extract date component.
    # If 'Time' is datetime.time, we can combine.
    
    try:
        air_df['DATE_TIME'] = pd.to_datetime(air_df['Date'].astype(str) + ' ' + air_df['Time'].astype(str))
    except Exception as e:
        print(f"Error creating DATE_TIME in air quality data: {e}")
        # manual fallback if needed, but let's see.
        pass

    # Drop original Date/Time columns to avoid confusion
    if 'Date' in air_df.columns:
        air_df.drop(columns=['Date'], inplace=True)
    if 'Time' in air_df.columns:
        air_df.drop(columns=['Time'], inplace=True)

    # --- Handling Missing Values in Air Quality ---
    # In some datasets, -200 is used for null.
    air_df.replace(-200, np.nan, inplace=True)
    
    # Impute missing values (forward fill for time series is often good, or interpolation)
    air_df = air_df.interpolate(method='linear')
    
    # Drop rows that still have NaNs (if any, at the start)
    air_df.dropna(inplace=True)

    print("Preprocessing timestamps complete.")
    
    # --- Check Timestamps and Merge ---
    # Solar data is every 15 mins. Air quality might be hourly.
    # We need to resample or merge with nearest tolerance.
    
    # Sort both
    gen_df.sort_values('DATE_TIME', inplace=True)
    air_df.sort_values('DATE_TIME', inplace=True)
    
    # Merging
    # using merge_asof to handle different sampling rates (matching to nearest or backward)
    # direction='nearest' matches the closest time. 
    # tolerance=pd.Timedelta('30min') to ensure we don't match very far away data
    
    merged_df = pd.merge_asof(gen_df, air_df, on='DATE_TIME', direction='nearest', tolerance=pd.Timedelta('30min'))
    
    # Drop rows where merge failed (no weather data found close enough)
    merged_df.dropna(subset=air_df.columns.difference(['DATE_TIME']), inplace=True)
    
    print(f"Merged Data Shape: {merged_df.shape}")
    print("Columns:", merged_df.columns.tolist())
    
    return merged_df

if __name__ == "__main__":
    df = load_and_preprocess_data()
    if df is not None:
        df.to_csv('merged_data.csv', index=False)
        print("Merged data saved to 'merged_data.csv'")
