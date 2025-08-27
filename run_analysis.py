#!/usr/bin/env python3
"""
Quick Start Script for COVID-19 Analysis
=========================================

This script provides a simple interface to run the complete COVID-19 time series analysis.
Perfect for final year project demonstration and evaluation.

Usage:
    python run_analysis.py

Or with custom parameters:
    python run_analysis.py --help

Author: [Your Name]
Project: COVID-19 Time Series Analysis with fbProphet
"""

import os
import sys
import argparse
import json
from datetime import datetime

def print_banner():
    """Print project banner"""
    banner = """
    ╔════════════════════════════════════════════════════════════╗
    ║                COVID-19 Time Series Analysis               ║
    ║                    Final Year Project                      ║
    ║                                                            ║
    ║        Prophet-based Epidemic Modeling for India          ║
    ║              with Lockdown Phase Analysis                  ║
    ╚════════════════════════════════════════════════════════════╝
    """
    print(banner)
    print(f"🚀 Starting analysis at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 64)

def check_dependencies():
    """Check if all required packages are installed"""
    required_packages = [
        'pandas', 'numpy', 'matplotlib', 'seaborn', 'plotly', 
        'prophet', 'sklearn', 'scipy', 'requests'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ Missing required packages:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\n📦 Install missing packages with:")
        print(f"   pip install {' '.join(missing_packages)}")
        return False
    
    print("✅ All dependencies satisfied")
    return True

def create_config(args):
    """Create configuration dictionary from arguments"""
    config = {
        'data_source': args.data_source,
        'forecast_periods': args.forecast_days,
        'output_dir': args.output_dir,
        'population': 1380000000,  # India population
        'cross_validation_initial': '365 days',
        'cross_validation_period': '30 days',
        'cross_validation_horizon': '90 days',
        'save_plots': True,
        'interactive_dashboard': False  # Set to False for batch processing
    }
    
    return config

def run_quick_analysis(config):
    """Run a quick version of the analysis for demonstration"""
    print("🔄 Running Quick Analysis Mode...")
    print("   (Optimized for speed and demonstration)")
    
    # Import modules
    try:
        sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        from covid_data_processor import COVIDDataProcessor
        from prophet_epidemic_model import ProphetEpidemicModel
    except ImportError as e:
        print(f"❌ Failed to import modules: {e}")
        print("📁 Make sure all Python files are in the same directory")
        return None
    
    results = {}
    
    # Step 1: Data Processing
    print("\n📊 Step 1/4: Processing COVID-19 data...")
    processor = COVIDDataProcessor()
    data = processor.process_data(source=config['data_source'])
    results['data'] = data
    results['phase_summary'] = processor.get_phase_summary()
    print(f"   ✅ Processed {len(data)} data points from {data['date'].min()} to {data['date'].max()}")
    
    # Step 2: Prophet Modeling
    print("\n🔮 Step 2/4: Training Prophet model...")
    model = ProphetEpidemicModel(population=config['population'])
    
    # Prepare data
    prophet_data = model.prepare_prophet_data(data, 'daily_cases')
    prophet_data_with_phases, lockdown_phases = model.create_lockdown_regressors(
        data.merge(prophet_data, left_on='date', right_on='ds', how='inner')
    )
    
    # Split data
    split_date = data['date'].quantile(0.8)  # Use 80% for training
    train_data = prophet_data_with_phases[prophet_data_with_phases['ds'] < split_date].copy()
    
    # Train model
    prophet_model = model.build_prophet_model(train_data, lockdown_phases)
    forecast = model.make_forecast(prophet_model, periods=config['forecast_periods'])
    results['forecast'] = forecast
    print(f"   ✅ Model trained on {len(train_data)} samples, forecast generated for {config['forecast_periods']} days")
    
    # Step 3: Basic Epidemic Modeling
    print("\n🦠 Step 3/4: Running epidemic analysis...")
    try:
        sir_result = model.fit_sir_model(data, 'post_lockdown')  # Focus on one phase for quick demo
        results['sir_model'] = sir_result
        print("   ✅ SIR model fitted successfully")
    except Exception as e:
        print(f"   ⚠️  SIR modeling skipped: {e}")
        results['sir_model'] = None
    
    # Step 4: Generate Basic Visualizations
    print("\n📈 Step 4/4: Creating visualizations...")
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        # Create output directory
        os.makedirs(config['output_dir'], exist_ok=True)
        
        # Plot 1: Time series overview
        plt.figure(figsize=(15, 10))
        
        plt.subplot(2, 2, 1)
        plt.plot(data['date'], data['daily_cases'], label='Daily Cases', alpha=0.7)
        plt.plot(data['date'], data['cases_7day_avg'], label='7-day Average', linewidth=2)
        plt.title('COVID-19 Daily Cases - India')
        plt.xlabel('Date')
        plt.ylabel('Daily Cases')
        plt.legend()
        plt.xticks(rotation=45)
        
        plt.subplot(2, 2, 2)
        phase_summary = data.groupby('lockdown_phase')['daily_cases'].mean()
        plt.bar(range(len(phase_summary)), phase_summary.values)
        plt.title('Average Daily Cases by Lockdown Phase')
        plt.xlabel('Lockdown Phase')
        plt.ylabel('Average Daily Cases')
        plt.xticks(range(len(phase_summary)), [p.replace('_', ' ') for p in phase_summary.index], rotation=45)
        
        plt.subplot(2, 2, 3)
        plt.plot(data['date'], data['total_cases'], label='Total Cases', color='red')
        plt.title('Cumulative Cases')
        plt.xlabel('Date')
        plt.ylabel('Total Cases')
        plt.xticks(rotation=45)
        
        plt.subplot(2, 2, 4)
        plt.plot(data['date'], data['growth_rate']*100, label='Growth Rate (%)', color='orange')
        plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        plt.title('Daily Growth Rate')
        plt.xlabel('Date')
        plt.ylabel('Growth Rate (%)')
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig(os.path.join(config['output_dir'], 'covid_analysis_overview.png'), dpi=300, bbox_inches='tight')
        print("   ✅ Overview plot saved")
        
        # Plot 2: Prophet forecast
        plt.figure(figsize=(12, 6))
        
        # Plot actual data
        plt.plot(data['date'], data['daily_cases'], label='Actual Cases', color='blue', alpha=0.7)
        
        # Plot forecast (future data only)
        forecast_future = forecast[forecast['ds'] > data['date'].max()]
        if len(forecast_future) > 0:
            plt.plot(forecast_future['ds'], forecast_future['yhat'], 
                    label='Prophet Forecast', color='red', linestyle='--')
            plt.fill_between(forecast_future['ds'], 
                           forecast_future['yhat_lower'], 
                           forecast_future['yhat_upper'], 
                           alpha=0.3, color='red', label='Uncertainty')
        
        plt.axvline(x=data['date'].max(), color='green', linestyle=':', alpha=0.7, label='Forecast Start')
        plt.title('COVID-19 Prophet Forecast - India')
        plt.xlabel('Date')
        plt.ylabel('Daily Cases')
        plt.legend()
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(config['output_dir'], 'prophet_forecast.png'), dpi=300, bbox_inches='tight')
        print("   ✅ Forecast plot saved")
        
        plt.close('all')  # Close all figures to free memory
        
    except Exception as e:
        print(f"   ⚠️  Visualization creation failed: {e}")
    
    # Step 5: Generate Summary Report
    print("\n📄 Generating summary report...")
    try:
        generate_quick_report(results, config)
        print("   ✅ Report generated")
    except Exception as e:
        print(f"   ⚠️  Report generation failed: {e}")
    
    return results

def generate_quick_report(results, config):
    """Generate a quick summary report"""
    data = results['data']
    forecast = results.get('forecast')
    
    report_content = f"""# COVID-19 Analysis Quick Report
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Data Summary
- **Analysis Period**: {data['date'].min()} to {data['date'].max()}
- **Total Data Points**: {len(data):,}
- **Peak Daily Cases**: {data['daily_cases'].max():,} on {data.loc[data['daily_cases'].idxmax(), 'date']}
- **Total Cases**: {data['total_cases'].iloc[-1]:,}
- **Total Deaths**: {data['total_deaths'].iloc[-1]:,}
- **Current CFR**: {data['cfr'].iloc[-1]:.2f}%
- **Current Recovery Rate**: {data['recovery_rate'].iloc[-1]:.2f}%

## Lockdown Phase Analysis
"""
    
    # Add phase summary
    phase_summary = results.get('phase_summary')
    if phase_summary is not None:
        for phase in phase_summary.index:
            avg_cases = phase_summary.loc[phase, ('daily_cases', 'mean')]
            max_cases = phase_summary.loc[phase, ('daily_cases', 'max')]
            
            report_content += f"""
### {phase.replace('_', ' ').title()}
- Average Daily Cases: {avg_cases:,.0f}
- Peak Daily Cases: {max_cases:,.0f}
"""
    
    if forecast is not None:
        future_forecast = forecast[forecast['ds'] > data['date'].max()]
        if len(future_forecast) > 0:
            report_content += f"""
## Forecast Summary
- **Forecast Period**: {config['forecast_periods']} days
- **Next 30 days average**: {future_forecast.head(30)['yhat'].mean():,.0f} cases/day
- **Trend**: {"Decreasing" if future_forecast['yhat'].iloc[-1] < future_forecast['yhat'].iloc[0] else "Increasing"}
"""
    
    report_content += f"""
## Model Configuration
- Data Source: {config['data_source']}
- Population: {config['population']:,}
- Output Directory: {config['output_dir']}

## Files Generated
- `covid_analysis_overview.png`: Main analysis plots
- `prophet_forecast.png`: Forecast visualization
- `quick_report.md`: This summary report

---
*Analysis completed using Prophet-based epidemic modeling*
"""
    
    # Save report
    with open(os.path.join(config['output_dir'], 'quick_report.md'), 'w') as f:
        f.write(report_content)

def main():
    """Main function with command line interface"""
    parser = argparse.ArgumentParser(
        description='COVID-19 Time Series Analysis - Quick Start',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_analysis.py                          # Run with default settings
  python run_analysis.py --forecast-days 120     # Custom forecast period
  python run_analysis.py --data-source api       # Use API data (if available)
  python run_analysis.py --output-dir my_results # Custom output directory

For full analysis with all features, use:
  python main_analysis_script.py
        """
    )
    
    parser.add_argument('--data-source', choices=['api', 'sample'], default='sample',
                       help='Data source (default: sample)')
    parser.add_argument('--forecast-days', type=int, default=90,
                       help='Forecast period in days (default: 90)')
    parser.add_argument('--output-dir', default='quick_results',
                       help='Output directory (default: quick_results)')
    parser.add_argument('--full-analysis', action='store_true',
                       help='Run complete analysis (slower but comprehensive)')
    parser.add_argument('--check-deps', action='store_true',
                       help='Check dependencies and exit')
    
    args = parser.parse_args()
    
    # Print banner
    print_banner()
    
    # Check dependencies
    if args.check_deps:
        check_dependencies()
        return
    
    if not check_dependencies():
        print("\n❌ Cannot proceed without required dependencies")
        print("💡 Run with --check-deps to see detailed requirements")
        return
    
    # Create configuration
    config = create_config(args)
    
    print(f"\n⚙️  Configuration:")
    for key, value in config.items():
        print(f"   {key}: {value}")
    
    try:
        if args.full_analysis:
            print("\n🔄 Running FULL analysis (this may take several minutes)...")
            # Import and run full analysis
            from main_analysis_script import COVID19AnalysisPipeline
            pipeline = COVID19AnalysisPipeline()
            pipeline.config.update(config)
            results = pipeline.run_complete_analysis()
        else:
            # Run quick analysis
            results = run_quick_analysis(config)
        
        if results:
            print("\n" + "="*64)
            print("✅ ANALYSIS COMPLETED SUCCESSFULLY!")
            print("="*64)
            print(f"📁 Results saved to: {config['output_dir']}/")
            print("📊 Generated files:")
            print("   - covid_analysis_overview.png")
            print("   - prophet_forecast.png") 
            print("   - quick_report.md")
            print("\n💡 For comprehensive analysis with all features:")
            print("   python run_analysis.py --full-analysis")
            print("\n🎯 Your final year project is ready for presentation!")
            
    except KeyboardInterrupt:
        print("\n\n⏹️  Analysis interrupted by user")
    except Exception as e:
        print(f"\n❌ Analysis failed with error: {str(e)}")
        print("\n🔧 Troubleshooting tips:")
        print("   1. Check that all Python files are in the same directory")
        print("   2. Verify all dependencies are installed")
        print("   3. Try with --data-source sample if API fails")
        print("   4. Use --check-deps to verify installation")
        raise

if __name__ == "__main__":
    main()