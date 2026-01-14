import pandas as pd
import glob
import os

def check_data_quality():
    files = glob.glob("data/raw/*_15m.parquet")
    report = []
    
    for file in files:
        symbol = os.path.basename(file).split('_')[0]
        df = pd.read_parquet(file)
        
        # Check for missing values
        missing_vals = df.isnull().sum().sum()
        
        # Check for time gaps
        df = df.sort_values('timestamp')
        df['diff'] = df['timestamp'].diff().dt.total_seconds() / 60
        # Expected diff is 15 minutes. Gaps are where diff > 15
        gaps = df[df['diff'] > 15]
        
        report.append({
            "Symbol": symbol,
            "Total Candles": len(df),
            "Start": df['timestamp'].min(),
            "End": df['timestamp'].max(),
            "Missing Values": missing_vals,
            "Gaps Count": len(gaps),
            "Max Gap (min)": gaps['diff'].max() if not gaps.empty else 0
        })
        
    report_df = pd.DataFrame(report)
    print(report_df.to_string())
    
    # Save report
    report_df.to_csv("data/data_quality_report.csv", index=False)

if __name__ == "__main__":
    check_data_quality()
