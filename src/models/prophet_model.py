#!/usr/bin/env python3
"""
COVID-19 Prophet Time Series Forecasting Model
Author: Your Name
Date: August 2024
"""

import pandas as pd
import numpy as np
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics
from prophet.plot import plot_cross_validation_metric
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class CovidProphetModel:
    """
    Facebook Prophet model for COVID-19 time series forecasting
    Includes lockdown effects, vaccination impact, and seasonal patterns
    """
    
    def __init__(self, region='India', metric='cases'):
        """
        Initialize the Prophet model
        
        Args:
            region (str): Geographic region ('India', 'Karnataka', or district name)
            metric (str): COVID metric to forecast ('cases', 'deaths', 'recovered', 'vaccinated')
        """
        self.region = region
        self.metric = metric
        self.model = None
        self.forecast = None
        self.performance_metrics = None
        self.is_trained = False
        
        # Model configuration
        self.model_params = {
            'growth': 'logistic',  # Logistic growth for epidemic curves
            'seasonality_mode': 'multiplicative',
            'weekly_seasonality': True,
            'yearly_seasonality': True,
            'daily_seasonality': False,
            'changepoint_prior_scale': 0.05,
            'seasonality_prior_scale': 10,
            'holidays_prior_scale': 10,
            'mcmc_samples': 0,
            'interval_width': 0.8,
            'uncertainty_samples': 1000
        }
    
    def prepare_data(self, df):
        """
        Prepare data for Prophet model
        
        Args:
            df (pd.DataFrame): Raw COVID data with columns ['date', metric]
            
        Returns:
            pd.DataFrame: Prepared data with 'ds' and 'y' columns
        """
        # Create Prophet format dataframe
        prophet_df = df.copy()
        prophet_df['ds'] = pd.to_datetime(prophet_df['date'])
        prophet_df['y'] = prophet_df[self.metric].astype(float)
        
        # Handle missing values
        prophet_df['y'] = prophet_df['y'].fillna(method='ffill').fillna(0)
        
        # Remove outliers (values beyond 3 standard deviations)
        mean_val = prophet_df['y'].mean()
        std_val = prophet_df['y'].std()
        prophet_df['y'] = np.where(
            np.abs(prophet_df['y'] - mean_val) > 3 * std_val,
            mean_val,
            prophet_df['y']
        )
        
        # Add capacity for logistic growth (set to 2x max observed value)
        if self.model_params['growth'] == 'logistic':
            prophet_df['cap'] = prophet_df['y'].max() * 2
            prophet_df['floor'] = 0
        
        # Sort by date
        prophet_df = prophet_df.sort_values('ds').reset_index(drop=True)
        
        return prophet_df[['ds', 'y', 'cap', 'floor']] if 'cap' in prophet_df.columns else prophet_df[['ds', 'y']]
    
    def add_lockdown_regressors(self, df):
        """
        Add lockdown phases as external regressors
        
        Args:
            df (pd.DataFrame): Prophet formatted dataframe
            
        Returns:
            pd.DataFrame: Dataframe with lockdown regressors
        """
        # Define lockdown periods
        lockdown_periods = {
            'lockdown_1': ('2020-03-25', '2020-05-03'),
            'lockdown_2': ('2020-05-04', '2020-05-17'),
            'lockdown_3': ('2020-05-18', '2020-05-31'),
            'partial_lockdown': ('2020-06-01', '2020-07-31'),
            'second_wave_restrictions': ('2021-04-01', '2021-05-31')
        }
        
        for phase, (start, end) in lockdown_periods.items():
            df[phase] = 0
            mask = (df['ds'] >= start) & (df['ds'] <= end)
            df.loc[mask, phase] = 1
            
        return df
    
    def add_vaccination_regressor(self, df, vaccination_data=None):
        """
        Add vaccination rates as external regressor
        
        Args:
            df (pd.DataFrame): Prophet formatted dataframe
            vaccination_data (pd.DataFrame): Daily vaccination data
            
        Returns:
            pd.DataFrame: Dataframe with vaccination regressor
        """
        if vaccination_data is not None:
            # Merge vaccination data
            vaccination_data['ds'] = pd.to_datetime(vaccination_data['date'])
            df = df.merge(vaccination_data[['ds', 'daily_vaccinated']], 
                         on='ds', how='left')
            df['vaccination_rate'] = df['daily_vaccinated'].fillna(0)
        else:
            # Simulate vaccination rollout (starts Jan 16, 2021)
            vaccination_start = pd.to_datetime('2021-01-16')
            df['vaccination_rate'] = 0
            
            mask = df['ds'] >= vaccination_start
            days_since_start = (df.loc[mask, 'ds'] - vaccination_start).dt.days
            
            # Logistic growth for vaccination rollout
            max_daily_vax = 1000000  # 1 million per day at peak
            growth_rate = 0.1
            df.loc[mask, 'vaccination_rate'] = max_daily_vax / (1 + np.exp(-growth_rate * (days_since_start - 60)))
            
        return df
    
    def add_climate_regressors(self, df, climate_data=None):
        """
        Add climate variables as external regressors
        
        Args:
            df (pd.DataFrame): Prophet formatted dataframe
            climate_data (pd.DataFrame): Daily climate data
            
        Returns:
            pd.DataFrame: Dataframe with climate regressors
        """
        if climate_data is not None:
            climate_data['ds'] = pd.to_datetime(climate_data['date'])
            df = df.merge(climate_data[['ds', 'temperature', 'humidity', 'rainfall']], 
                         on='ds', how='left')
        else:
            # Simulate seasonal climate patterns for India
            df['day_of_year'] = df['ds'].dt.dayofyear
            
            # Temperature (higher in summer, lower in winter)
            df['temperature'] = 25 + 10 * np.sin(2 * np.pi * (df['day_of_year'] - 80) / 365)
            
            # Humidity (higher during monsoon)
            df['humidity'] = 60 + 20 * np.sin(2 * np.pi * (df['day_of_year'] - 150) / 365)
            
            # Rainfall (monsoon pattern)
            monsoon_mask = (df['day_of_year'] >= 150) & (df['day_of_year'] <= 240)
            df['rainfall'] = np.where(monsoon_mask, 
                                    5 + 10 * np.random.random(len(df)),
                                    np.random.random(len(df)))
        
        # Fill missing values
        for col in ['temperature', 'humidity', 'rainfall']:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].mean())
        
        return df
    
    def get_indian_holidays(self):
        """
        Define major Indian holidays and festivals
        
        Returns:
            pd.DataFrame: Holidays dataframe for Prophet
        """
        holidays = pd.DataFrame({
            'holiday': [
                'Diwali', 'Dussehra', 'Holi', 'Eid_ul_Fitr', 'Eid_ul_Adha',
                'Christmas', 'New_Year', 'Independence_Day', 'Republic_Day',
                'Gandhi_Jayanti', 'Karva_Chauth', 'Dhanteras'
            ],
            'ds': pd.to_datetime([
                '2020-11-14', '2020-10-25', '2021-03-29', '2020-05-24', '2020-07-31',
                '2020-12-25', '2021-01-01', '2020-08-15', '2020-01-26',
                '2020-10-02', '2020-11-04', '2020-11-12'
            ]),
            'lower_window': [-2, -1, -1, -1, -1, -1, 0, 0, 0, 0, -1, -1],
            'upper_window': [3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1]
        })
        
        # Add multi-year holidays
        years = [2020, 2021, 2022, 2023, 2024]
        all_holidays = []
        
        for year in years:
            year_holidays = holidays.copy()
            year_holidays['ds'] = year_holidays['ds'].apply(lambda x: x.replace(year=year))
            all_holidays.append(year_holidays)
        
        return pd.concat(all_holidays, ignore_index=True)
    
    def build_model(self):
        """
        Build and configure the Prophet model
        
        Returns:
            Prophet: Configured Prophet model
        """
        # Initialize model with parameters
        model = Prophet(**self.model_params)
        
        # Add custom seasonalities
        model.add_seasonality(
            name='monthly',
            period=30.5,
            fourier_order=5,
            prior_scale=10
        )
        
        # Add lockdown regressors
        lockdown_phases = ['lockdown_1', 'lockdown_2', 'lockdown_3', 
                          'partial_lockdown', 'second_wave_restrictions']
        for phase in lockdown_phases:
            model.add_regressor(phase, prior_scale=0.5)
        
        # Add vaccination regressor
        model.add_regressor('vaccination_rate', prior_scale=0.1, mode='multiplicative')
        
        # Add climate regressors
        model.add_regressor('temperature', prior_scale=0.1)
        model.add_regressor('humidity', prior_scale=0.1)
        model.add_regressor('rainfall', prior_scale=0.05)
        
        # Add holidays
        holidays = self.get_indian_holidays()
        model.holidays = holidays
        
        return model
    
    def train_model(self, data):
        """
        Train the Prophet model
        
        Args:
            data (pd.DataFrame): Training data
            
        Returns:
            Prophet: Trained Prophet model
        """
        # Prepare data
        prophet_data = self.prepare_data(data)
        
        # Add regressors
        prophet_data = self.add_lockdown_regressors(prophet_data)
        prophet_data = self.add_vaccination_regressor(prophet_data)
        prophet_data = self.add_climate_regressors(prophet_data)
        
        # Build model
        self.model = self.build_model()
        
        # Fit model
        print(f"Training Prophet model for {self.region} - {self.metric}")
        self.model.fit(prophet_data)
        self.is_trained = True
        
        print("Model training completed successfully!")
        return self.model
    
    def create_future_dataframe(self, periods=30, freq='D'):
        """
        Create future dataframe for predictions
        
        Args:
            periods (int): Number of future periods to predict
            freq (str): Frequency of predictions ('D' for daily)
            
        Returns:
            pd.DataFrame: Future dataframe with regressors
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before creating future dataframe")
        
        # Create future dataframe
        future = self.model.make_future_dataframe(periods=periods, freq=freq)
        
        # Add capacity for logistic growth
        if self.model_params['growth'] == 'logistic':
            future['cap'] = future['y'].max() * 2 if 'y' in future.columns else 100000
            future['floor'] = 0
        
        # Add lockdown regressors (assume no future lockdowns)
        lockdown_phases = ['lockdown_1', 'lockdown_2', 'lockdown_3', 
                          'partial_lockdown', 'second_wave_restrictions']
        for phase in lockdown_phases:
            future[phase] = 0
        
        # Add vaccination regressor (continue current trend)
        vaccination_start = pd.to_datetime('2021-01-16')
        future['vaccination_rate'] = 0
        
        mask = future['ds'] >= vaccination_start
        days_since_start = (future.loc[mask, 'ds'] - vaccination_start).dt.days
        
        max_daily_vax = 1000000
        growth_rate = 0.1
        future.loc[mask, 'vaccination_rate'] = max_daily_vax / (1 + np.exp(-growth_rate * (days_since_start - 60)))
        
        # Add climate regressors (seasonal patterns)
        future['day_of_year'] = future['ds'].dt.dayofyear
        future['temperature'] = 25 + 10 * np.sin(2 * np.pi * (future['day_of_year'] - 80) / 365)
        future['humidity'] = 60 + 20 * np.sin(2 * np.pi * (future['day_of_year'] - 150) / 365)
        
        monsoon_mask = (future['day_of_year'] >= 150) & (future['day_of_year'] <= 240)
        future['rainfall'] = np.where(monsoon_mask, 5, 1)
        
        return future
    
    def generate_forecast(self, periods=30):
        """
        Generate forecast predictions
        
        Args:
            periods (int): Number of days to forecast
            
        Returns:
            pd.DataFrame: Forecast dataframe with predictions and intervals
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before generating forecast")
        
        # Create future dataframe
        future = self.create_future_dataframe(periods=periods)
        
        # Generate forecast
        print(f"Generating {periods}-day forecast...")
        self.forecast = self.model.predict(future)
        
        # Add additional metrics
        self.forecast['daily_change'] = self.forecast['yhat'].diff()
        self.forecast['growth_rate'] = self.forecast['yhat'].pct_change()
        
        print("Forecast generation completed!")
        return self.forecast
    
    def evaluate_model(self, initial='365 days', period='30 days', horizon='60 days'):
        """
        Evaluate model performance using cross-validation
        
        Args:
            initial (str): Initial training period
            period (str): Period between cutoffs
            horizon (str): Forecast horizon
            
        Returns:
            pd.DataFrame: Performance metrics
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")
        
        print("Performing cross-validation...")
        
        # Perform cross-validation
        cv_results = cross_validation(
            self.model,
            initial=initial,
            period=period,
            horizon=horizon,
            parallel='processes'
        )
        
        # Calculate performance metrics
        self.performance_metrics = performance_metrics(cv_results)
        
        print("Model evaluation completed!")
        print("\nPerformance Metrics:")
        print(self.performance_metrics[['mape', 'rmse', 'mae']].mean())
        
        return self.performance_metrics
    
    def plot_forecast(self, figsize=(15, 10)):
        """
        Plot forecast results
        
        Args:
            figsize (tuple): Figure size
        """
        if self.forecast is None:
            raise ValueError("Forecast must be generated before plotting")
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle(f'COVID-19 Prophet Forecast - {self.region} ({self.metric})', fontsize=16)
        
        # Main forecast plot
        ax1 = axes[0, 0]
        self.model.plot(self.forecast, ax=ax1)
        ax1.set_title('Forecast with Confidence Intervals')
        ax1.set_xlabel('Date')
        ax1.set_ylabel(f'{self.metric.title()}')
        
        # Components plot
        ax2 = axes[0, 1]
        trend = self.forecast[['ds', 'trend']].dropna()
        ax2.plot(trend['ds'], trend['trend'])
        ax2.set_title('Trend Component')
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Trend')
        
        # Seasonality plot
        ax3 = axes[1, 0]
        if 'weekly' in self.forecast.columns:
            weekly = self.forecast[['ds', 'weekly']].dropna()
            ax3.plot(weekly['ds'], weekly['weekly'])
        ax3.set_title('Weekly Seasonality')
        ax3.set_xlabel('Date')
        ax3.set_ylabel('Weekly Effect')
        
        # Residuals plot (if actual data available)
        ax4 = axes[1, 1]
        if 'y' in self.forecast.columns:
            residuals = self.forecast['y'] - self.forecast['yhat']
            ax4.scatter(self.forecast['ds'], residuals, alpha=0.5)
            ax4.axhline(y=0, color='r', linestyle='--')
        ax4.set_title('Residuals')
        ax4.set_xlabel('Date')
        ax4.set_ylabel('Residual')
        
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def plot_components(self, figsize=(15, 12)):
        """
        Plot forecast components
        
        Args:
            figsize (tuple): Figure size
        """
        if self.forecast is None:
            raise ValueError("Forecast must be generated before plotting components")
        
        fig = self.model.plot_components(self.forecast, figsize=figsize)
        plt.suptitle(f'Prophet Model Components - {self.region} ({self.metric})', fontsize=16)
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def get_forecast_summary(self, days=30):
        """
        Get summary of forecast predictions
        
        Args:
            days (int): Number of future days to summarize
            
        Returns:
            dict: Forecast summary statistics
        """
        if self.forecast is None:
            raise ValueError("Forecast must be generated before getting summary")
        
        # Get future predictions only
        future_mask = self.forecast['ds'] > self.forecast['ds'].max() - pd.Timedelta(days=days)
        future_forecast = self.forecast[future_mask]
        
        summary = {
            'region': self.region,
            'metric': self.metric,
            'forecast_period': f'{days} days',
            'avg_predicted': future_forecast['yhat'].mean(),
            'max_predicted': future_forecast['yhat'].max(),
            'min_predicted': future_forecast['yhat'].min(),
            'avg_uncertainty': (future_forecast['yhat_upper'] - future_forecast['yhat_lower']).mean(),
            'trend_direction': 'increasing' if future_forecast['trend'].iloc[-1] > future_forecast['trend'].iloc[0] else 'decreasing',
            'confidence_score': 1 - (future_forecast['yhat_upper'] - future_forecast['yhat_lower']).mean() / future_forecast['yhat'].mean()
        }
        
        return summary
    
    def save_model(self, filepath):
        """
        Save trained model to file
        
        Args:
            filepath (str): Path to save model
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        import joblib
        
        model_data = {
            'model': self.model,
            'forecast': self.forecast,
            'performance_metrics': self.performance_metrics,
            'region': self.region,
            'metric': self.metric,
            'model_params': self.model_params
        }
        
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """
        Load trained model from file
        
        Args:
            filepath (str): Path to load model from
        """
        import joblib
        
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.forecast = model_data.get('forecast')
        self.performance_metrics = model_data.get('performance_metrics')
        self.region = model_data['region']
        self.metric = model_data['metric']
        self.model_params = model_data['model_params']
        self.is_trained = True
        
        print(f"Model loaded from {filepath}")

# Example usage and testing
if __name__ == "__main__":
    # Create sample data
    dates = pd.date_range('2020-01-01', '2024-08-28', freq='D')
    np.random.seed(42)
    
    # Simulate COVID case data with realistic patterns
    base_cases = 100
    trend = np.cumsum(np.random.normal(5, 10, len(dates)))
    seasonal = 50 * np.sin(2 * np.pi * np.arange(len(dates)) / 365.25)
    weekly = 20 * np.sin(2 * np.pi * np.arange(len(dates)) / 7)
    noise = np.random.normal(0, 20, len(dates))
    
    cases = np.maximum(0, base_cases + trend + seasonal + weekly + noise)
    
    # Add lockdown effects
    lockdown_1_mask = (dates >= '2020-03-25') & (dates <= '2020-05-03')
    cases[lockdown_1_mask] *= 0.3
    
    # Add vaccination effects (reduction after Jan 2021)
    vax_start = dates >= '2021-01-16'
    vax_effect = 1 - 0.7 * np.minimum(1, (dates[vax_start] - pd.to_datetime('2021-01-16')).days / 365)
    cases[vax_start] *= vax_effect
    
    # Create dataframe
    sample_data = pd.DataFrame({
        'date': dates,
        'cases': cases.astype(int),
        'deaths': (cases * 0.02).astype(int),
        'recovered': (cases * 0.95).astype(int)
    })
    
    # Test the model
    print("Testing COVID-19 Prophet Model")
    print("=" * 50)
    
    # Initialize model
    model = CovidProphetModel(region='Karnataka', metric='cases')
    
    # Train model
    trained_model = model.train_model(sample_data)
    
    # Generate forecast
    forecast = model.generate_forecast(periods=60)
    
    # Evaluate model
    metrics = model.evaluate_model()
    
    # Get forecast summary
    summary = model.get_forecast_summary(days=30)
    print("\nForecast Summary:")
    for key, value in summary.items():
        print(f"{key}: {value}")
    
    # Plot results
    model.plot_forecast()
    model.plot_components()
    
    print("\nModel testing completed successfully!")