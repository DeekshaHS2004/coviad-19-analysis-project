import pandas as pd
import numpy as np
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.integrate import odeint
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings

warnings.filterwarnings('ignore')

class ProphetEpidemicModel:
    def __init__(self, population=1380000000):  # India's population
        self.population = population
        self.prophet_model = None
        self.sir_params = {}
        self.forecasts = {}
        self.performance_metrics = {}
        
    def prepare_prophet_data(self, df, target_column='daily_cases'):
        """Prepare data for Prophet modeling"""
        prophet_df = df[['date', target_column]].copy()
        prophet_df.columns = ['ds', 'y']
        prophet_df = prophet_df.dropna()
        prophet_df = prophet_df[prophet_df['y'] >= 0]  # Remove negative values
        
        return prophet_df
    
    def create_lockdown_regressors(self, df):
        """Create lockdown phase regressors for Prophet"""
        df = df.copy()
        
        # Create binary indicators for each phase
        lockdown_phases = ['pre_lockdown', 'phase_1', 'phase_2', 'phase_3', 'phase_4', 
                          'unlock_1', 'unlock_2', 'post_lockdown']
        
        for phase in lockdown_phases:
            df[f'lockdown_{phase}'] = (df['lockdown_phase'] == phase).astype(int)
            
        return df, lockdown_phases
    
    def build_prophet_model(self, train_data, lockdown_phases=None):
        """Build and train Prophet model with lockdown regressors"""
        
        # Initialize Prophet with epidemic-specific parameters
        model = Prophet(
            growth='logistic',  # Logistic growth for epidemic curves
            yearly_seasonality=False,
            weekly_seasonality=True,
            daily_seasonality=False,
            seasonality_mode='additive',
            changepoint_prior_scale=0.05,  # More sensitive to trend changes
            seasonality_prior_scale=10.0,
            holidays_prior_scale=10.0,
            mcmc_samples=0,
            interval_width=0.8,
            uncertainty_samples=1000
        )
        
        # Add lockdown regressors if available
        if lockdown_phases:
            for phase in lockdown_phases:
                model.add_regressor(f'lockdown_{phase}')
        
        # Set capacity for logistic growth (maximum potential cases)
        train_data['cap'] = self.population * 0.7  # Assuming 70% max infection rate
        train_data['floor'] = 0
        
        # Fit the model
        model.fit(train_data)
        self.prophet_model = model
        
        return model
    
    def make_forecast(self, model, periods=90, include_history=True):
        """Generate forecasts using the trained Prophet model"""
        
        # Create future dataframe
        future = model.make_future_dataframe(periods=periods, include_history=include_history)
        future['cap'] = self.population * 0.7
        future['floor'] = 0
        
        # Add lockdown regressors to future dataframe
        # Assume post-lockdown conditions for future periods
        lockdown_phases = ['pre_lockdown', 'phase_1', 'phase_2', 'phase_3', 'phase_4', 
                          'unlock_1', 'unlock_2', 'post_lockdown']
        
        for phase in lockdown_phases:
            if f'lockdown_{phase}' in model.extra_regressors:
                if phase == 'post_lockdown':
                    future[f'lockdown_{phase}'] = 1  # Assume post-lockdown scenario
                else:
                    future[f'lockdown_{phase}'] = 0
        
        # Generate forecast
        forecast = model.predict(future)
        
        return forecast
    
    def sir_model(self, y, t, beta, gamma, N):
        """SIR model differential equations"""
        S, I, R = y
        dSdt = -beta * S * I / N
        dIdt = beta * S * I / N - gamma * I
        dRdt = gamma * I
        return dSdt, dIdt, dRdt
    
    def fit_sir_model(self, df, lockdown_phase='all'):
        """Fit SIR model to the data"""
        
        if lockdown_phase != 'all':
            df_phase = df[df['lockdown_phase'] == lockdown_phase].copy()
        else:
            df_phase = df.copy()
        
        # Use cumulative cases for SIR fitting
        I_data = df_phase['total_cases'].values
        R_data = df_phase['total_recovered'].values
        S_data = self.population - I_data - R_data
        
        # Initial conditions
        S0, I0, R0 = S_data[0], I_data[0], R_data[0]
        
        # Time points
        t = np.arange(len(df_phase))
        
        # Estimate parameters (simplified approach)
        # In practice, you would use optimization to fit these parameters
        beta = 0.3  # Transmission rate
        gamma = 0.1  # Recovery rate
        
        # Solve SIR equations
        sol = odeint(self.sir_model, (S0, I0, R0), t, args=(beta, gamma, self.population))
        
        sir_results = pd.DataFrame({
            'date': df_phase['date'].values,
            'S_predicted': sol[:, 0],
            'I_predicted': sol[:, 1],
            'R_predicted': sol[:, 2],
            'S_actual': S_data,
            'I_actual': I_data,
            'R_actual': R_data
        })
        
        # Store parameters
        self.sir_params[lockdown_phase] = {'beta': beta, 'gamma': gamma}
        
        return sir_results
    
    def evaluate_model_performance(self, actual_data, forecast_data, metric_columns=['yhat']):
        """Evaluate model performance using various metrics"""
        
        # Align dates
        merged_data = pd.merge(actual_data, forecast_data, left_on='ds', right_on='ds', how='inner')
        
        metrics = {}
        
        for col in metric_columns:
            if col in merged_data.columns:
                actual = merged_data['y'].values
                predicted = merged_data[col].values
                
                metrics[f'{col}_mae'] = mean_absolute_error(actual, predicted)
                metrics[f'{col}_mse'] = mean_squared_error(actual, predicted)
                metrics[f'{col}_rmse'] = np.sqrt(mean_squared_error(actual, predicted))
                metrics[f'{col}_mape'] = np.mean(np.abs((actual - predicted) / actual)) * 100
                metrics[f'{col}_r2'] = r2_score(actual, predicted)
        
        return metrics
    
    def cross_validate_prophet(self, prophet_data, initial='365 days', period='30 days', horizon='90 days'):
        """Perform cross-validation for Prophet model"""
        
        if self.prophet_model is None:
            raise ValueError("Prophet model not trained yet. Call build_prophet_model first.")
        
        # Perform cross-validation
        cv_results = cross_validation(
            self.prophet_model, 
            initial=initial, 
            period=period, 
            horizon=horizon,
            parallel='processes'
        )
        
        # Calculate performance metrics
        cv_metrics = performance_metrics(cv_results)
        
        return cv_results, cv_metrics
    
    def scenario_forecasting(self, model, scenarios, periods=90):
        """Generate forecasts for different lockdown scenarios"""
        
        forecasts = {}
        
        for scenario_name, lockdown_settings in scenarios.items():
            # Create future dataframe
            future = model.make_future_dataframe(periods=periods, include_history=False)
            future['cap'] = self.population * 0.7
            future['floor'] = 0
            
            # Set lockdown regressors based on scenario
            lockdown_phases = ['pre_lockdown', 'phase_1', 'phase_2', 'phase_3', 'phase_4', 
                              'unlock_1', 'unlock_2', 'post_lockdown']
            
            for phase in lockdown_phases:
                if f'lockdown_{phase}' in model.extra_regressors:
                    future[f'lockdown_{phase}'] = lockdown_settings.get(phase, 0)
            
            # Generate forecast
            forecast = model.predict(future)
            forecasts[scenario_name] = forecast
        
        return forecasts
    
    def calculate_epidemic_metrics(self, forecast_data):
        """Calculate key epidemic metrics from forecasts"""
        
        metrics = {}
        
        # Peak prediction
        peak_idx = forecast_data['yhat'].idxmax()
        metrics['peak_date'] = forecast_data.loc[peak_idx, 'ds']
        metrics['peak_cases'] = forecast_data.loc[peak_idx, 'yhat']
        
        # Total projected cases
        metrics['total_projected_cases'] = forecast_data['yhat'].sum()
        
        # Duration of epidemic (days with > 100 daily cases)
        epidemic_days = len(forecast_data[forecast_data['yhat'] > 100])
        metrics['epidemic_duration_days'] = epidemic_days
        
        # Growth rate
        forecast_data['growth_rate'] = forecast_data['yhat'].pct_change()
        metrics['avg_growth_rate'] = forecast_data['growth_rate'].mean()
        
        return metrics
    
    def plot_forecast_with_phases(self, actual_data, forecast_data, title="COVID-19 Forecast with Lockdown Phases"):
        """Create comprehensive forecast visualization"""
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Daily Cases Forecast', 'Forecast Components', 
                          'Uncertainty Intervals', 'Phase-wise Comparison'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": True}, {"secondary_y": False}]]
        )
        
        # Main forecast plot
        fig.add_trace(
            go.Scatter(x=actual_data['ds'], y=actual_data['y'], 
                      mode='lines', name='Actual Cases', line=dict(color='blue')),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(x=forecast_data['ds'], y=forecast_data['yhat'], 
                      mode='lines', name='Forecast', line=dict(color='red')),
            row=1, col=1
        )
        
        # Add uncertainty bands
        fig.add_trace(
            go.Scatter(x=forecast_data['ds'], y=forecast_data['yhat_upper'],
                      fill=None, mode='lines', line_color='rgba(0,0,0,0)', showlegend=False),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(x=forecast_data['ds'], y=forecast_data['yhat_lower'],
                      fill='tonexty', mode='lines', line_color='rgba(0,0,0,0)',
                      name='Uncertainty', fillcolor='rgba(255,0,0,0.2)'),
            row=1, col=1
        )
        
        # Components plot (trend)
        fig.add_trace(
            go.Scatter(x=forecast_data['ds'], y=forecast_data['trend'], 
                      mode='lines', name='Trend', line=dict(color='green')),
            row=1, col=2
        )
        
        # Weekly seasonality
        if 'weekly' in forecast_data.columns:
            fig.add_trace(
                go.Scatter(x=forecast_data['ds'], y=forecast_data['weekly'], 
                          mode='lines', name='Weekly Pattern', line=dict(color='orange')),
                row=2, col=1
            )
        
        fig.update_layout(
            title=title,
            height=800,
            showlegend=True
        )
        
        return fig

# Example usage
if __name__ == "__main__":
    # This would typically be imported and used with the COVIDDataProcessor
    print("ProphetEpidemicModel class ready for use.")
    print("Initialize with: model = ProphetEpidemicModel()")
    print("Use with processed COVID data from COVIDDataProcessor.")