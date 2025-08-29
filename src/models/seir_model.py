#!/usr/bin/env python3
"""
SEIR Epidemic Model for COVID-19 Analysis
Includes vaccination, lockdown effects, and variant dynamics
Author: Your Name
Date: August 2024
"""

import numpy as np
import pandas as pd
from scipy.integrate import odeint, solve_ivp
from scipy.optimize import minimize, differential_evolution
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta

class SEIRModel:
    """
    Enhanced SEIR model with vaccination, interventions, and multiple variants
    S: Susceptible
    E: Exposed  
    I: Infectious
    R: Recovered
    V: Vaccinated
    D: Deaths
    """
    
    def __init__(self, population, initial_conditions=None):
        """
        Initialize SEIR model
        
        Args:
            population (int): Total population
            initial_conditions (dict): Initial values for compartments
        """
        self.N = population  # Total population
        
        # Default initial conditions
        self.initial_conditions = initial_conditions or {
            'S': population - 1,
            'E': 1,
            'I': 0, 
            'R': 0,
            'V': 0,
            'D': 0
        }
        
        # Model parameters with realistic COVID-19 values
        self.params = {
            'beta': 0.5,           # Transmission rate
            'sigma': 1/5.1,        # Incubation rate (1/incubation period)
            'gamma': 1/10.0,       # Recovery rate (1/infectious period)
            'mu': 0.001,           # Death rate
            'alpha': 0.0,          # Vaccination rate (doses per day / population)
            'vaccine_efficacy': 0.85,  # Vaccine effectiveness
            'waning_immunity': 1/365,  # Rate of immunity loss
            'variant_advantage': 1.0,   # Variant transmission advantage
        }
        
        # Intervention parameters
        self.interventions = {
            'lockdown_effectiveness': 0.0,  # Reduction in transmission
            'mask_effectiveness': 0.0,      # Reduction in transmission  
            'social_distancing': 0.0,       # Reduction in contacts
            'testing_isolation': 0.0,       # Testing and isolation effect
        }
        
        # Time-varying parameters
        self.time_varying_params = {}
        
        # Results storage
        self.results = None
        self.t_span = None
        
    def set_parameters(self, **kwargs):
        """
        Set model parameters
        
        Args:
            **kwargs: Parameter values to update
        """
        for key, value in kwargs.items():
            if key in self.params:
                self.params[key] = value
            elif key in self.interventions:
                self.interventions[key] = value
            else:
                print(f"Warning: Unknown parameter '{key}'")
    
    def add_time_varying_parameter(self, param_name, time_points, values):
        """
        Add time-varying parameter
        
        Args:
            param_name (str): Name of parameter
            time_points (list): Time points for parameter changes
            values (list): Parameter values at each time point
        """
        self.time_varying_params[param_name] = {
            'times': np.array(time_points),
            'values': np.array(values)
        }
    
    def get_time_varying_param(self, param_name, t):
        """
        Get parameter value at time t
        
        Args:
            param_name (str): Parameter name
            t (float): Time point
            
        Returns:
            float: Parameter value
        """
        if param_name not in self.time_varying_params:
            return self.params.get(param_name, 0)
        
        times = self.time_varying_params[param_name]['times']
        values = self.time_varying_params[param_name]['values']
        
        return np.interp(t, times, values)
    
    def effective_transmission_rate(self, t):
        """
        Calculate effective transmission rate with interventions
        
        Args:
            t (float): Time point
            
        Returns:
            float: Effective transmission rate
        """
        base_beta = self.get_time_varying_param('beta', t)
        
        # Apply intervention effects multiplicatively
        effectiveness = (
            (1 - self.get_time_varying_param('lockdown_effectiveness', t)) *
            (1 - self.get_time_varying_param('mask_effectiveness', t)) *
            (1 - self.get_time_varying_param('social_distancing', t)) *
            (1 - self.get_time_varying_param('testing_isolation', t))
        )
        
        # Apply variant advantage
        variant_factor = self.get_time_varying_param('variant_advantage', t)
        
        return base_beta * effectiveness * variant_factor
    
    def seir_equations(self, t, y):
        """
        SEIR differential equations with vaccination and interventions
        
        Args:
            t (float): Time
            y (array): Current state [S, E, I, R, V, D]
            
        Returns:
            array: Derivatives [dS/dt, dE/dt, dI/dt, dR/dt, dV/dt, dD/dt]
        """
        S, E, I, R, V, D = y
        
        # Get time-varying parameters
        beta = self.effective_transmission_rate(t)
        sigma = self.get_time_varying_param('sigma', t)
        gamma = self.get_time_varying_param('gamma', t)
        mu = self.get_time_varying_param('mu', t)
        alpha = self.get_time_varying_param('alpha', t)
        vaccine_efficacy = self.get_time_varying_param('vaccine_efficacy', t)
        waning = self.get_time_varying_param('waning_immunity', t)
        
        # Force of infection
        lambda_t = beta * I / self.N
        
        # Differential equations
        dSdt = -lambda_t * S - alpha * S + waning * (R + V * (1 - vaccine_efficacy))
        dEdt = lambda_t * S - sigma * E
        dIdt = sigma * E - gamma * I - mu * I
        dRdt = gamma * I - waning * R
        dVdt = alpha * S - waning * V * (1 - vaccine_efficacy)
        dDdt = mu * I
        
        return [dSdt, dEdt, dIdt, dRdt, dVdt, dDdt]
    
    def solve_model(self, t_span=365, dt=1):
        """
        Solve the SEIR model
        
        Args:
            t_span (int): Time span in days
            dt (float): Time step
            
        Returns:
            tuple: (time_points, solution_array)
        """
        # Time points
        t_eval = np.arange(0, t_span + dt, dt)
        
        # Initial conditions
        y0 = [
            self.initial_conditions['S'],
            self.initial_conditions['E'], 
            self.initial_conditions['I'],
            self.initial_conditions['R'],
            self.initial_conditions['V'],
            self.initial_conditions['D']
        ]
        
        # Solve ODE system
        solution = solve_ivp(
            self.seir_equations,
            (0, t_span),
            y0,
            t_eval=t_eval,
            method='RK45',
            rtol=1e-8,
            atol=1e-10
        )
        
        # Store results
        self.t_span = t_eval
        self.results = pd.DataFrame({
            'time': t_eval,
            'S': solution.y[0],
            'E': solution.y[1], 
            'I': solution.y[2],
            'R': solution.y[3],
            'V': solution.y[4],
            'D': solution.y[5],
            'total_infected': solution.y[1] + solution.y[2],
            'cumulative_infected': self.N - solution.y[0],
            'daily_cases': np.gradient(self.N - solution.y[0]),
            'daily_deaths': np.gradient(solution.y[5])
        })
        
        return t_eval, solution.y
    
    def calculate_r0(self):
        """
        Calculate basic reproduction number R0
        
        Returns:
            float: Basic reproduction number
        """
        beta = self.params['beta']
        gamma = self.params['gamma']
        mu = self.params['mu']
        
        return beta / (gamma + mu)
    
    def calculate_effective_r(self, t=None):
        """
        Calculate effective reproduction number Rt
        
        Args:
            t (float): Time point (if None, calculate for all times)
            
        Returns:
            float or array: Effective reproduction number
        """
        if t is not None:
            # Calculate for specific time
            beta = self.effective_transmission_rate(t)
            gamma = self.params['gamma']
            mu = self.params['mu']
            
            # Get current susceptible fraction
            if self.results is not None:
                time_idx = np.argmin(np.abs(self.results['time'] - t))
                S_frac = self.results['S'].iloc[time_idx] / self.N
            else:
                S_frac = 1.0  # Assume fully susceptible
            
            return beta * S_frac / (gamma + mu)
        else:
            # Calculate for all time points
            if self.results is None:
                raise ValueError("Model must be solved first")
            
            rt_values = []
            for i, time in enumerate(self.results['time']):
                beta = self.effective_transmission_rate(time)
                S_frac = self.results['S'].iloc[i] / self.N
                rt = beta * S_frac / (self.params['gamma'] + self.params['mu'])
                rt_values.append(rt)
            
            self.results['Rt'] = rt_values
            return np.array(rt_values)
    
    def add_lockdown_scenario(self, lockdown_periods, effectiveness=0.7):
        """
        Add lockdown interventions
        
        Args:
            lockdown_periods (list): List of (start_day, end_day) tuples
            effectiveness (float): Lockdown effectiveness (0-1)
        """
        # Create time series for lockdown effectiveness
        max_time = max([end for start, end in lockdown_periods]) + 10
        times = np.arange(0, max_time)
        lockdown_values = np.zeros(len(times))
        
        for start, end in lockdown_periods:
            mask = (times >= start) & (times <= end)
            lockdown_values[mask] = effectiveness
        
        self.add_time_varying_parameter('lockdown_effectiveness', times, lockdown_values)
    
    def add_vaccination_scenario(self, start_day, max_daily_rate, rollout_duration=180):
        """
        Add vaccination campaign
        
        Args:
            start_day (int): Day vaccination starts
            max_daily_rate (float): Maximum daily vaccination rate (fraction of population)
            rollout_duration (int): Days to reach maximum rate
        """
        times = np.arange(0, 730)  # 2 years
        vax_rates = np.zeros(len(times))
        
        # Logistic rollout
        for i, t in enumerate(times):
            if t >= start_day:
                days_since_start = t - start_day
                if days_since_start < rollout_duration:
                    # Logistic growth phase
                    rate = max_daily_rate / (1 + np.exp(-0.1 * (days_since_start - rollout_duration/2)))
                else:
                    # Maintenance phase
                    rate = max_daily_rate * 0.5  # Reduced rate after initial rollout
                vax_rates[i] = rate
        
        self.add_time_varying_parameter('alpha', times, vax_rates)
    
    def add_variant_scenario(self, introduction_day, advantage_factor, takeover_duration=60):
        """
        Add new variant introduction
        
        Args:
            introduction_day (int): Day variant is introduced
            advantage_factor (float): Transmission advantage (e.g., 1.5 for 50% more transmissible)
            takeover_duration (int): Days for variant to become dominant
        """
        times = np.arange(0, 730)
        variant_factors = np.ones(len(times))
        
        for i, t in enumerate(times):
            if t >= introduction_day:
                days_since = t - introduction_day
                # Logistic takeover
                proportion = 1 / (1 + np.exp(-0.1 * (days_since - takeover_duration/2)))
                variant_factors[i] = 1 + (advantage_factor - 1) * proportion
        
        self.add_time_varying_parameter('variant_advantage', times, variant_factors)
    
    def fit_to_data(self, observed_data, fit_params=['beta', 'mu'], method='differential_evolution'):
        """
        Fit model parameters to observed data
        
        Args:
            observed_data (pd.DataFrame): Observed data with columns ['time', 'cases', 'deaths']
            fit_params (list): Parameters to fit
            method (str): Optimization method
            
        Returns:
            dict: Fitted parameters and goodness of fit
        """
        def objective_function(params_to_fit):
            # Update parameters
            for i, param_name in enumerate(fit_params):
                self.params[param_name] = params_to_fit[i]
            
            # Solve model
            try:
                t, sol = self.solve_model(t_span=int(observed_data['time'].max()))
                
                # Calculate error
                model_cases = np.gradient(self.N - sol[0])  # Daily cases
                model_deaths = np.gradient(sol[5])  # Daily deaths
                
                # Interpolate to match observed data times
                obs_times = observed_data['time'].values
                interp_cases = np.interp(obs_times, self.t_span, model_cases)
                interp_deaths = np.interp(obs_times, self.t_span, model_deaths)
                
                # Calculate weighted error (cases + deaths)
                case_error = np.mean((observed_data['cases'] - interp_cases)**2)
                death_error = np.mean((observed_data['deaths'] - interp_deaths)**2) * 100  # Weight deaths more
                
                return case_error + death_error
                
            except Exception as e:
                return 1e10  # Return large error if solver fails
        
        # Parameter bounds
        bounds = {
            'beta': (0.1, 2.0),
            'sigma': (0.1, 1.0),
            'gamma': (0.05, 0.5),
            'mu': (0.0001, 0.1),
            'alpha': (0.0, 0.01),
            'vaccine_efficacy': (0.5, 1.0)
        }
        
        param_bounds = [bounds[param] for param in fit_params]
        
        # Optimization
        if method == 'differential_evolution':
            result = differential_evolution(objective_function, param_bounds, seed=42)
        else:
            # Use initial guess
            x0 = [self.params[param] for param in fit_params]
            result = minimize(objective_function, x0, bounds=param_bounds, method='L-BFGS-B')
        
        # Update parameters with fitted values
        fitted_params = {}
        for i, param_name in enumerate(fit_params):
            self.params[param_name] = result.x[i]
            fitted_params[param_name] = result.x[i]
        
        # Calculate goodness of fit
        final_error = result.fun
        
        return {
            'fitted_parameters': fitted_params,
            'final_error': final_error,
            'optimization_success': result.success,
            'r0': self.calculate_r0()
        }
    
    def simulate_scenarios(self, scenarios, t_span=365):
        """
        Run multiple scenarios and compare outcomes
        
        Args:
            scenarios (dict): Dictionary of scenario configurations
            t_span (int): Simulation time span
            
        Returns:
            dict: Results for each scenario
        """
        scenario_results = {}
        
        # Store original parameters
        original_params = self.params.copy()
        original_interventions = self.interventions.copy()
        
        for scenario_name, config in scenarios.items():
            print(f"Running scenario: {scenario_name}")
            
            # Reset to original parameters
            self.params = original_params.copy()
            self.interventions = original_interventions.copy()
            
            # Apply scenario configuration
            if 'parameters' in config:
                self.set_parameters(**config['parameters'])
            
            if 'lockdowns' in config:
                self.add_lockdown_scenario(config['lockdowns'], config.get('lockdown_effectiveness', 0.7))
            
            if 'vaccination' in config:
                vax_config = config['vaccination']
                self.add_vaccination_scenario(
                    vax_config['start_day'],
                    vax_config['max_rate'],
                    vax_config.get('rollout_duration', 180)
                )
            
            if 'variant' in config:
                var_config = config['variant']
                self.add_variant_scenario(
                    var_config['introduction_day'],
                    var_config['advantage'],
                    var_config.get('takeover_duration', 60)
                )
            
            # Solve model
            t, sol = self.solve_model(t_span=t_span)
            
            # Store results
            scenario_results[scenario_name] = {
                'time': t,
                'solution': sol,
                'peak_infections': self.results['I'].max(),
                'total_deaths': self.results['D'].iloc[-1],
                'attack_rate': (self.N - self.results['S'].iloc[-1]) / self.N,
                'peak_day': self.results['time'][self.results['I'].idxmax()],
                'r0': self.calculate_r0()
            }
        
        return scenario_results
    
    def plot_results(self, figsize=(15, 12)):
        """
        Plot SEIR model results
        
        Args:
            figsize (tuple): Figure size
        """
        if self.results is None:
            raise ValueError("Model must be solved before plotting")
        
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        fig.suptitle(f'SEIR Model Results - Population: {self.N:,}', fontsize=16)
        
        # Convert time to dates for better visualization
        start_date = pd.to_datetime('2020-01-01')
        dates = [start_date + timedelta(days=int(t)) for t in self.results['time']]
        
        # Plot 1: All compartments
        ax1 = axes[0, 0]
        ax1.plot(dates, self.results['S'], label='Susceptible', color='blue')
        ax1.plot(dates, self.results['E'], label='Exposed', color='orange')
        ax1.plot(dates, self.results['I'], label='Infectious', color='red')
        ax1.plot(dates, self.results['R'], label='Recovered', color='green')
        ax1.plot(dates, self.results['V'], label='Vaccinated', color='purple')
        ax1.set_title('SEIR Compartments')
        ax1.set_ylabel('Population')
        ax1.legend()
        ax1.tick_params(axis='x', rotation=45)
        
        # Plot 2: Daily cases and deaths
        ax2 = axes[0, 1]
        ax2.plot(dates, self.results['daily_cases'], label='Daily Cases', color='red')
        ax2_twin = ax2.twinx()
        ax2_twin.plot(dates, self.results['daily_deaths'], label='Daily Deaths', color='black', linestyle='--')
        ax2.set_title('Daily Cases and Deaths')
        ax2.set_ylabel('Daily Cases')
        ax2_twin.set_ylabel('Daily Deaths')
        ax2.legend(loc='upper left')
        ax2_twin.legend(loc='upper right')
        ax2.tick_params(axis='x', rotation=45)
        
        # Plot 3: Effective R
        ax3 = axes[0, 2]
        rt_values = self.calculate_effective_r()
        ax3.plot(dates, rt_values, label='Rt', color='red', linewidth=2)
        ax3.axhline(y=1, color='black', linestyle='--', alpha=0.7, label='Rt = 1')
        ax3.set_title('Effective Reproduction Number (Rt)')
        ax3.set_ylabel('Rt')
        ax3.legend()
        ax3.tick_params(axis='x', rotation=45)
        
        # Plot 4: Cumulative metrics
        ax4 = axes[1, 0]
        ax4.plot(dates, self.results['cumulative_infected'], label='Total Infected', color='red')
        ax4.plot(dates, self.results['R'], label='Recovered', color='green')
        ax4.plot(dates, self.results['D'], label='Deaths', color='black')
        ax4.plot(dates, self.results['V'], label='Vaccinated', color='purple')
        ax4.set_title('Cumulative Outcomes')
        ax4.set_ylabel('Population')
        ax4.legend()
        ax4.tick_params(axis='x', rotation=45)
        
        # Plot 5: Active infections
        ax5 = axes[1, 1]
        ax5.plot(dates, self.results['I'], label='Active Infections', color='red', linewidth=2)
        ax5.fill_between(dates, self.results['I'], alpha=0.3, color='red')
        ax5.set_title('Active Infections Over Time')
        ax5.set_ylabel('Active Cases')
        ax5.tick_params(axis='x', rotation=45)
        
        # Plot 6: Attack rate and vaccination coverage
        ax6 = axes[1, 2]
        attack_rate = (self.N - self.results['S']) / self.N * 100
        vax_coverage = self.results['V'] / self.N * 100
        ax6.plot(dates, attack_rate, label='Attack Rate (%)', color='red')
        ax6.plot(dates, vax_coverage, label='Vaccination Coverage (%)', color='purple')
        ax6.set_title('Population Impact')
        ax6.set_ylabel('Percentage (%)')
        ax6.legend()
        ax6.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def generate_report(self):
        """
        Generate comprehensive model report
        
        Returns:
            dict: Model summary report
        """
        if self.results is None:
            raise ValueError("Model must be solved before generating report")
        
        # Calculate key metrics
        peak_infections = self.results['I'].max()
        peak_day = self.results['time'][self.results['I'].idxmax()]
        total_deaths = self.results['D'].iloc[-1]
        attack_rate = (self.N - self.results['S'].iloc[-1]) / self.N
        final_vaccination = self.results['V'].iloc[-1] / self.N
        
        # Calculate Rt statistics
        rt_values = self.calculate_effective_r()
        days_above_1 = np.sum(rt_values > 1)
        
        report = {
            'model_parameters': self.params,
            'population': self.N,
            'simulation_days': len(self.results),
            'basic_r0': self.calculate_r0(),
            'peak_infections': int(peak_infections),
            'peak_day': int(peak_day),
            'total_deaths': int(total_deaths),
            'attack_rate_percent': round(attack_rate * 100, 2),
            'final_vaccination_coverage': round(final_vaccination * 100, 2),
            'days_rt_above_1': int(days_above_1),
            'case_fatality_rate': round((total_deaths / (self.N - self.results['S'].iloc[-1])) * 100, 3),
            'herd_immunity_threshold': round((1 - 1/self.calculate_r0()) * 100, 2)
        }
        
        return report

class MultiVariantSEIR(SEIRModel):
    """
    Extended SEIR model with multiple virus variants
    """
    
    def __init__(self, population, num_variants=2, initial_conditions=None):
        """
        Initialize multi-variant SEIR model
        
        Args:
            population (int): Total population
            num_variants (int): Number of variants to track
            initial_conditions (dict): Initial conditions
        """
        super().__init__(population, initial_conditions)
        
        self.num_variants = num_variants
        
        # Variant-specific parameters
        self.variant_params = []
        for i in range(num_variants):
            self.variant_params.append({
                'beta': 0.5 * (1 + i * 0.3),  # Increasing transmissibility
                'sigma': 1/5.1,
                'gamma': 1/10.0,
                'mu': 0.001 * (1 + i * 0.2),  # Increasing severity
                'immune_escape': 0.1 * i,     # Immune escape factor
                'vaccine_escape': 0.05 * i    # Vaccine escape factor
            })
    
    def multi_variant_equations(self, t, y):
        """
        Multi-variant SEIR equations
        
        Args:
            t (float): Time
            y (array): Current state
            
        Returns:
            array: Derivatives
        """
        # Unpack compartments for each variant
        # S, E1, I1, R1, E2, I2, R2, ..., V, D
        S = y[0]
        V = y[-2]
        D = y[-1]
        
        variants = []
        for i in range(self.num_variants):
            start_idx = 1 + i * 3
            E_i = y[start_idx]
            I_i = y[start_idx + 1] 
            R_i = y[start_idx + 2]
            variants.append((E_i, I_i, R_i))
        
        # Calculate force of infection for each variant
        lambda_total = 0
        for i, (E_i, I_i, R_i) in enumerate(variants):
            beta_i = self.variant_params[i]['beta']
            lambda_total += beta_i * I_i / self.N
        
        # Differential equations
        derivatives = []
        
        # Susceptible
        alpha = self.get_time_varying_param('alpha', t)
        waning = self.get_time_varying_param('waning_immunity', t)
        
        total_R = sum([R_i for E_i, I_i, R_i in variants])
        dSdt = -lambda_total * S - alpha * S + waning * total_R
        derivatives.append(dSdt)
        
        # Each variant
        for i, (E_i, I_i, R_i) in enumerate(variants):
            beta_i = self.variant_params[i]['beta']
            sigma_i = self.variant_params[i]['sigma']
            gamma_i = self.variant_params[i]['gamma']
            mu_i = self.variant_params[i]['mu']
            
            # Account for cross-immunity and immune escape
            escape_factor = self.variant_params[i]['immune_escape']
            effective_S = S + escape_factor * total_R
            
            lambda_i = beta_i * I_i / self.N
            
            dEidt = lambda_i * effective_S - sigma_i * E_i
            dIidt = sigma_i * E_i - gamma_i * I_i - mu_i * I_i
            dRidt = gamma_i * I_i - waning * R_i
            
            derivatives.extend([dEidt, dIidt, dRidt])
        
        # Vaccinated
        vaccine_efficacy = self.get_time_varying_param('vaccine_efficacy', t)
        dVdt = alpha * S - waning * V * (1 - vaccine_efficacy)
        derivatives.append(dVdt)
        
        # Deaths (sum across all variants)
        total_deaths = sum([self.variant_params[i]['mu'] * variants[i][1] for i in range(self.num_variants)])
        dDdt = total_deaths
        derivatives.append(dDdt)
        
        return derivatives

class SEIRParameterEstimator:
    """
    Parameter estimation utilities for SEIR models
    """
    
    @staticmethod
    def estimate_r0_from_growth(growth_rate, generation_time=5.1):
        """
        Estimate R0 from exponential growth rate
        
        Args:
            growth_rate (float): Exponential growth rate per day
            generation_time (float): Mean generation time
            
        Returns:
            float: Estimated R0
        """
        return 1 + growth_rate * generation_time
    
    @staticmethod
    def estimate_case_fatality_rate(deaths, confirmed_cases, lag_days=14):
        """
        Estimate case fatality rate with lag adjustment
        
        Args:
            deaths (pd.Series): Daily deaths
            confirmed_cases (pd.Series): Daily confirmed cases  
            lag_days (int): Lag between case confirmation and death
            
        Returns:
            float: Estimated CFR
        """
        # Shift cases by lag period
        shifted_cases = confirmed_cases.shift(lag_days)
        
        # Calculate CFR
        total_deaths = deaths.sum()
        total_lagged_cases = shifted_cases.sum()
        
        if total_lagged_cases > 0:
            return total_deaths / total_lagged_cases
        else:
            return 0.0
    
    @staticmethod
    def estimate_hospitalization_rate(hospitalized, confirmed_cases, lag_days=5):
        """
        Estimate hospitalization rate
        
        Args:
            hospitalized (pd.Series): Daily hospitalizations
            confirmed_cases (pd.Series): Daily confirmed cases
            lag_days (int): Lag between case confirmation and hospitalization
            
        Returns:
            float: Estimated hospitalization rate
        """
        shifted_cases = confirmed_cases.shift(lag_days)
        total_hospitalized = hospitalized.sum()
        total_lagged_cases = shifted_cases.sum()
        
        if total_lagged_cases > 0:
            return total_hospitalized / total_lagged_cases
        else:
            return 0.0

# Example usage and testing
if __name__ == "__main__":
    # Test the SEIR model with realistic COVID-19 scenarios
    
    print("Testing Enhanced SEIR Model for COVID-19")
    print("=" * 50)
    
    # Initialize model for Karnataka (population ~65 million)
    karnataka_population = 65000000
    
    initial_conditions = {
        'S': karnataka_population - 100,
        'E': 50,
        'I': 50,
        'R': 0,
        'V': 0,
        'D': 0
    }
    
    model = SEIRModel(karnataka_population, initial_conditions)
    
    # Set realistic COVID-19 parameters
    model.set_parameters(
        beta=0.6,           # Higher transmission rate
        sigma=1/5.1,        # 5.1 day incubation period
        gamma=1/10.0,       # 10 day infectious period  
        mu=0.015,           # 1.5% case fatality rate
        vaccine_efficacy=0.85,
        waning_immunity=1/180  # 6 months immunity duration
    )
    
    # Add lockdown scenarios
    karnataka_lockdowns = [
        (84, 123),   # March 25 - May 3, 2020 (Lockdown 1)
        (124, 137),  # May 4 - May 17, 2020 (Lockdown 2)
        (138, 151),  # May 18 - May 31, 2020 (Lockdown 3)
        (456, 486)   # April 2021 second wave restrictions
    ]
    
    model.add_lockdown_scenario(karnataka_lockdowns, effectiveness=0.75)
    
    # Add vaccination scenario (started Jan 16, 2021)
    model.add_vaccination_scenario(
        start_day=380,  # Jan 16, 2021
        max_daily_rate=0.003,  # 0.3% of population per day
        rollout_duration=120
    )
    
    # Add Delta variant (more transmissible)
    model.add_variant_scenario(
        introduction_day=400,  # Around Feb 2021
        advantage_factor=1.6,  # 60% more transmissible
        takeover_duration=45
    )
    
    print(f"Model R0: {model.calculate_r0():.2f}")
    
    # Solve model for 2 years
    t, solution = model.solve_model(t_span=730)
    
    # Generate report
    report = model.generate_report()
    
    print("\nModel Results Summary:")
    print(f"Peak Infections: {report['peak_infections']:,}")
    print(f"Peak Day: {report['peak_day']:.0f}")
    print(f"Total Deaths: {report['total_deaths']:,}")
    print(f"Attack Rate: {report['attack_rate_percent']:.1f}%")
    print(f"Final Vaccination Coverage: {report['final_vaccination_coverage']:.1f}%")
    print(f"Case Fatality Rate: {report['case_fatality_rate']:.2f}%")
    
    # Plot results
    fig = model.plot_results()
    
    # Test scenario comparison
    print("\nRunning scenario comparison...")
    
    scenarios = {
        'No_Intervention': {
            'parameters': {'beta': 0.6}
        },
        'Lockdown_Only': {
            'parameters': {'beta': 0.6},
            'lockdowns': karnataka_lockdowns,
            'lockdown_effectiveness': 0.7
        },
        'Vaccination_Only': {
            'parameters': {'beta': 0.6},
            'vaccination': {
                'start_day': 380,
                'max_rate': 0.003,
                'rollout_duration': 120
            }
        },
        'Combined_Strategy': {
            'parameters': {'beta': 0.6},
            'lockdowns': karnataka_lockdowns,
            'lockdown_effectiveness': 0.7,
            'vaccination': {
                'start_day': 380,
                'max_rate': 0.003,
                'rollout_duration': 120
            }
        }
    }
    
    # Reset model for scenario testing
    model_scenarios = SEIRModel(karnataka_population, initial_conditions)
    scenario_results = model_scenarios.simulate_scenarios(scenarios, t_span=730)
    
    print("\nScenario Comparison Results:")
    for scenario, results in scenario_results.items():
        print(f"\n{scenario}:")
        print(f"  Peak Infections: {results['peak_infections']:,}")
        print(f"  Total Deaths: {results['total_deaths']:,}")
        print(f"  Attack Rate: {results['attack_rate']:.1%}")
        print(f"  Peak Day: {results['peak_day']:.0f}")
    
    print("\nSEIR Model testing completed successfully!")