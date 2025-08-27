import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from prophet import Prophet
import warnings
import requests
from datetime import datetime, timedelta
from sklearn.metrics import mean_absolute_error, mean_squared_error
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

warnings.filterwarnings('ignore')

class COVIDDataProcessor:
    def __init__(self):
        self.data = None
        self.processed_data = None
        self.lockdown_phases = {
            'pre_lockdown': ('2020-01-30', '2020-03-24'),
            'phase_1': ('2020-03-25', '2020-04-14'),
            'phase_2': ('2020-04-15', '2020-05-03'),
            'phase_3': ('2020-05-04', '2020-05-17'),
            'phase_4': ('2020-05-18', '2020-05-31'),
            'unlock_1': ('2020-06-01', '2020-06-30'),
            'unlock_2': ('2020-07-01', '2020-07-31'),
            'post_lockdown': ('2020-08-01', '2021-12-31')
        }
        
    def load_covid_data(self, source='api'):
        """
        Load COVID-19 data for India from various sources
        """
        if source == 'api':
            try:
                # Using COVID-19 API for India data
                url = "https://disease.sh/v3/covid-19/historical/india?lastdays=all"
                response = requests.get(url)
                data = response.json()
                
                # Convert to DataFrame
                dates = list(data['timeline']['cases'].keys())
                cases = list(data['timeline']['cases'].values())
                deaths = list(data['timeline']['deaths'].values())
                recovered = list(data['timeline']['recovered'].values())
                
                df = pd.DataFrame({
                    'date': pd.to_datetime(dates),
                    'total_cases': cases,
                    'total_deaths': deaths,
                    'total_recovered': recovered
                })
                
            except Exception as e:
                print(f"API failed, using sample data: {e}")
                df = self._generate_sample_data()
                
        else:
            df = self._generate_sample_data()
            
        # Calculate daily cases
        df = df.sort_values('date').reset_index(drop=True)
        df['daily_cases'] = df['total_cases'].diff().fillna(df['total_cases'])
        df['daily_deaths'] = df['total_deaths'].diff().fillna(df['total_deaths'])
        df['daily_recovered'] = df['total_recovered'].diff().fillna(df['total_recovered'])
        
        # Ensure no negative values
        df['daily_cases'] = df['daily_cases'].clip(lower=0)
        df['daily_deaths'] = df['daily_deaths'].clip(lower=0)
        df['daily_recovered'] = df['daily_recovered'].clip(lower=0)
        
        self.data = df
        return df
    
    def _generate_sample_data(self):
        """Generate realistic sample COVID-19 data for India"""
        dates = pd.date_range('2020-01-30', '2021-12-31', freq='D')
        np.random.seed(42)
        
        total_cases = []
        base_cases = 0
        
        for i, date in enumerate(dates):
            # Pre-lockdown: exponential growth
            if date < pd.to_datetime('2020-03-25'):
                growth_rate = 0.15 + np.random.normal(0, 0.02)
            # Lockdown phases: reduced growth
            elif date < pd.to_datetime('2020-06-01'):
                growth_rate = 0.05 + np.random.normal(0, 0.01)
            # Unlock phases: increased growth
            elif date < pd.to_datetime('2020-09-01'):
                growth_rate = 0.08 + np.random.normal(0, 0.015)
            # Second wave building
            elif date < pd.to_datetime('2021-05-01'):
                growth_rate = 0.12 + np.random.normal(0, 0.02)
            # Second wave decline
            else:
                growth_rate = -0.02 + np.random.normal(0, 0.01)
            
            daily_increase = max(0, int(base_cases * growth_rate + np.random.normal(100, 50)))
            base_cases += daily_increase
            total_cases.append(base_cases)
        
        # Generate deaths and recovered based on cases
        death_rate = 0.015
        recovery_rate = 0.95
        
        total_deaths = [int(cases * death_rate * (0.8 + np.random.normal(0, 0.1))) for cases in total_cases]
        total_recovered = [int(cases * recovery_rate * (0.8 + np.random.normal(0, 0.1))) for cases in total_cases]
        
        df = pd.DataFrame({
            'date': dates,
            'total_cases': total_cases,
            'total_deaths': total_deaths,
            'total_recovered': total_recovered
        })
        
        return df
    
    def add_lockdown_phases(self, df):
        """Add lockdown phase information to the data"""
        df = df.copy()
        df['lockdown_phase'] = 'unknown'
        
        for phase, (start, end) in self.lockdown_phases.items():
            mask = (df['date'] >= pd.to_datetime(start)) & (df['date'] <= pd.to_datetime(end))
            df.loc[mask, 'lockdown_phase'] = phase
            
        return df
    
    def calculate_epidemiological_metrics(self, df):
        """Calculate key epidemiological metrics"""
        df = df.copy()
        
        # 7-day moving average
        df['cases_7day_avg'] = df['daily_cases'].rolling(window=7, center=True).mean()
        df['deaths_7day_avg'] = df['daily_deaths'].rolling(window=7, center=True).mean()
        
        # Growth rate (7-day average)
        df['growth_rate'] = df['cases_7day_avg'].pct_change().fillna(0)
        
        # Doubling time (in days)
        df['doubling_time'] = np.log(2) / (np.log(1 + df['growth_rate'].clip(lower=0.001)))
        df['doubling_time'] = df['doubling_time'].replace([np.inf, -np.inf], np.nan)
        
        # Case fatality rate
        df['cfr'] = (df['total_deaths'] / df['total_cases'] * 100).fillna(0)
        
        # Recovery rate
        df['recovery_rate'] = (df['total_recovered'] / df['total_cases'] * 100).fillna(0)
        
        # Active cases
        df['active_cases'] = df['total_cases'] - df['total_deaths'] - df['total_recovered']
        
        return df
    
    def preprocess_for_prophet(self, df, target_column='daily_cases'):
        """Prepare data for Prophet model"""
        prophet_df = df[['date', target_column]].copy()
        prophet_df.columns = ['ds', 'y']
        prophet_df = prophet_df.dropna()
        
        return prophet_df
    
    def process_data(self, source='sample'):
        """Complete data processing pipeline"""
        print("Loading COVID-19 data...")
        df = self.load_covid_data(source=source)
        
        print("Adding lockdown phase information...")
        df = self.add_lockdown_phases(df)
        
        print("Calculating epidemiological metrics...")
        df = self.calculate_epidemiological_metrics(df)
        
        self.processed_data = df
        print(f"Data processing complete. Shape: {df.shape}")
        print(f"Date range: {df['date'].min()} to {df['date'].max()}")
        
        return df
    
    def get_phase_summary(self, df=None):
        """Get summary statistics for each lockdown phase"""
        if df is None:
            df = self.processed_data
            
        summary = df.groupby('lockdown_phase').agg({
            'daily_cases': ['mean', 'std', 'sum'],
            'daily_deaths': ['mean', 'std', 'sum'],
            'growth_rate': 'mean',
            'doubling_time': 'mean',
            'cfr': 'mean',
            'date': ['min', 'max']
        }).round(2)
        
        return summary

# Example usage
if __name__ == "__main__":
    processor = COVIDDataProcessor()
    data = processor.process_data(source='sample')
    
    print("\nPhase Summary:")
    print(processor.get_phase_summary())
    
    print("\nFirst few rows:")
    print(data.head())