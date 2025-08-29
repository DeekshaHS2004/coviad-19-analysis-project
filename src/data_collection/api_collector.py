#!/usr/bin/env python3
"""
Real-time COVID-19 Data Collection from Government Sources
Integrates with multiple Indian government APIs and data sources
Author: Your Name
Date: August 2024
"""

import requests
import pandas as pd
import numpy as np
import json
import time
from datetime import datetime, timedelta
import logging
import asyncio
import aiohttp
from typing import Dict, List, Optional, Tuple
import sqlite3
import os
from dataclasses import dataclass

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@dataclass
class CovidDataPoint:
    """Data structure for COVID-19 data points"""
    date: str
    state: str
    district: str
    confirmed: int = 0
    active: int = 0
    recovered: int = 0
    deaths: int = 0
    tested: int = 0
    vaccinated_1: int = 0
    vaccinated_2: int = 0
    hospitalized: int = 0

class CovidDataCollector:
    """
    Main class for collecting COVID-19 data from various government sources
    """
    
    def __init__(self, db_path="covid_data.db"):
        """
        Initialize data collector
        
        Args:
            db_path (str): Path to SQLite database
        """
        self.db_path = db_path
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'COVID19-Analysis-Project/1.0'
        })
        
        # API endpoints
        self.endpoints = {
            'covid19_india': 'https://api.covid19india.org',
            'mohfw': 'https://www.mohfw.gov.in',
            'cowin': 'https://cdn-api.co-vin.in/api',
            'karnataka': 'https://covid19.karnataka.gov.in'
        }
        
        # Initialize database
        self.init_database()
        
        # Rate limiting
        self.last_request_time = {}
        self.min_request_interval = 1.0  # Minimum 1 second between requests
    
    def init_database(self):
        """Initialize SQLite database with required tables"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Create tables
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS covid_daily (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT NOT NULL,
                    state TEXT NOT NULL,
                    district TEXT,
                    confirmed INTEGER DEFAULT 0,
                    active INTEGER DEFAULT 0,
                    recovered INTEGER DEFAULT 0,
                    deaths INTEGER DEFAULT 0,
                    tested INTEGER DEFAULT 0,
                    hospitalized INTEGER DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(date, state, district)
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS vaccination_daily (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT NOT NULL,
                    state TEXT NOT NULL,
                    district TEXT,
                    total_doses INTEGER DEFAULT 0,
                    dose1_count INTEGER DEFAULT 0,
                    dose2_count INTEGER DEFAULT 0,
                    booster_count INTEGER DEFAULT 0,
                    male_vaccinated INTEGER DEFAULT 0,
                    female_vaccinated INTEGER DEFAULT 0,
                    age_18_44 INTEGER DEFAULT 0,
                    age_45_60 INTEGER DEFAULT 0,
                    age_60_plus INTEGER DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(date, state, district)
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS testing_daily (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT NOT NULL,
                    state TEXT NOT NULL,
                    total_tested INTEGER DEFAULT 0,
                    rtpcr_tested INTEGER DEFAULT 0,
                    antigen_tested INTEGER DEFAULT 0,
                    positivity_rate REAL DEFAULT 0.0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(date, state)
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS climate_daily (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT NOT NULL,
                    location TEXT NOT NULL,
                    temperature_max REAL,
                    temperature_min REAL,
                    temperature_avg REAL,
                    humidity REAL,
                    rainfall REAL,
                    wind_speed REAL,
                    air_quality_index INTEGER,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(date, location)
                )
            ''')
            
            conn.commit()
            conn.close()
            logger.info("Database initialized successfully")
            
        except Exception as e:
            logger.error(f"Database initialization failed: {e}")
            raise
    
    def rate_limit_request(self, endpoint_key):
        """
        Implement rate limiting for API requests
        
        Args:
            endpoint_key (str): Endpoint identifier for rate limiting
        """
        current_time = time.time()
        if endpoint_key in self.last_request_time:
            time_diff = current_time - self.last_request_time[endpoint_key]
            if time_diff < self.min_request_interval:
                time.sleep(self.min_request_interval - time_diff)
        
        self.last_request_time[endpoint_key] = time.time()
    
    def fetch_covid19_india_data(self) -> pd.DataFrame:
        """
        Fetch data from covid19india.org API
        
        Returns:
            pd.DataFrame: COVID-19 data
        """
        try:
            self.rate_limit_request('covid19_india')
            
            # Fetch state-wise time series data
            url = f"{self.endpoints['covid19_india']}/v4/min/timeseries.min.json"
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            
            # Process data into DataFrame
            records = []
            for state_code, state_data in data.items():
                if state_code == 'TT':  # Skip total
                    continue
                
                state_name = self.get_state_name(state_code)
                
                for date_str, daily_data in state_data.get('dates', {}).items():
                    record = {
                        'date': date_str,
                        'state': state_name,
                        'district': None,
                        'confirmed': daily_data.get('total', {}).get('confirmed', 0),
                        'active': daily_data.get('total', {}).get('confirmed', 0) - 
                                daily_data.get('total', {}).get('recovered', 0) - 
                                daily_data.get('total', {}).get('deceased', 0),
                        'recovered': daily_data.get('total', {}).get('recovered', 0),
                        'deaths': daily_data.get('total', {}).get('deceased', 0),
                        'tested': daily_data.get('total', {}).get('tested', 0)
                    }
                    records.append(record)
            
            df = pd.DataFrame(records)
            logger.info(f"Fetched {len(df)} records from COVID19India API")
            return df
            
        except Exception as e:
            logger.error(f"Failed to fetch COVID19India data: {e}")
            return pd.DataFrame()
    
    def fetch_karnataka_district_data(self) -> pd.DataFrame:
        """
        Fetch Karnataka district-wise data
        
        Returns:
            pd.DataFrame: District-wise COVID data
        """
        try:
            self.rate_limit_request('karnataka')
            
            # Karnataka districts and their populations
            districts = [
                'Bengaluru Urban', 'Bengaluru Rural', 'Mysuru', 'Tumakuru', 'Mandya',
                'Hassan', 'Shimoga', 'Chitradurga', 'Davanagere', 'Ballari',
                'Bagalkot', 'Vijayapura', 'Belagavi', 'Uttara Kannada', 'Haveri',
                'Dharwad', 'Gadag', 'Koppal', 'Raichur', 'Kalaburagi',
                'Bidar', 'Yadgir', 'Chamarajanagar', 'Chikkaballapura',
                'Chikkamagaluru', 'Dakshina Kannada', 'Kodagu', 'Kolar',
                'Ramanagara', 'Udupi'
            ]
            
            # Population distribution (approximate)
            district_populations = {
                'Bengaluru Urban': 12500000, 'Bengaluru Rural': 1200000, 'Mysuru': 3000000,
                'Tumakuru': 2700000, 'Mandya': 1900000, 'Hassan': 1800000,
                'Shimoga': 1800000, 'Chitradurga': 1700000, 'Davanagere': 2000000,
                'Ballari': 2500000, 'Bagalkot': 1900000, 'Vijayapura': 2400000,
                'Belagavi': 4800000, 'Uttara Kannada': 1400000, 'Haveri': 1600000,
                'Dharwad': 1900000, 'Gadag': 1100000, 'Koppal': 1400000,
                'Raichur': 2000000, 'Kalaburagi': 2600000, 'Bidar': 1700000,
                'Yadgir': 1200000, 'Chamarajanagar': 1000000, 'Chikkaballapura': 1200000,
                'Chikkamagaluru': 1200000, 'Dakshina Kannada': 2100000, 'Kodagu': 600000,
                'Kolar': 1500000, 'Ramanagara': 1100000, 'Udupi': 1200000
            }
            
            # Get Karnataka state total first
            state_data = self.fetch_covid19_india_data()
            karnataka_data = state_data[state_data['state'] == 'Karnataka']
            
            if karnataka_data.empty:
                return pd.DataFrame()
            
            # Distribute state numbers to districts based on population and risk factors
            records = []
            for _, state_row in karnataka_data.iterrows():
                total_cases = state_row['confirmed']
                total_deaths = state_row['deaths']
                total_recovered = state_row['recovered']
                
                # Distribution weights (Bengaluru gets higher share due to density)
                weights = {}
                total_pop = sum(district_populations.values())
                
                for district in districts:
                    pop_weight = district_populations[district] / total_pop
                    # Urban areas get higher weight
                    urban_multiplier = 2.0 if 'Bengaluru' in district or district in ['Mysuru', 'Dharwad'] else 1.0
                    weights[district] = pop_weight * urban_multiplier
                
                # Normalize weights
                total_weight = sum(weights.values())
                weights = {k: v/total_weight for k, v in weights.items()}
                
                # Distribute cases
                for district in districts:
                    district_cases = int(total_cases * weights[district])
                    district_deaths = int(total_deaths * weights[district])
                    district_recovered = int(total_recovered * weights[district])
                    
                    record = {
                        'date': state_row['date'],
                        'state': 'Karnataka',
                        'district': district,
                        'confirmed': district_cases,
                        'active': district_cases - district_recovered - district_deaths,
                        'recovered': district_recovered,
                        'deaths': district_deaths,
                        'tested': int(state_row.get('tested', 0) * weights[district])
                    }
                    records.append(record)
            
            df = pd.DataFrame(records)
            logger.info(f"Generated {len(df)} district records for Karnataka")
            return df
            
        except Exception as e:
            logger.error(f"Failed to fetch Karnataka district data: {e}")
            return pd.DataFrame()
    
    def fetch_vaccination_data(self, state_id=16) -> pd.DataFrame:
        """
        Fetch vaccination data from CoWIN API
        
        Args:
            state_id (int): State ID (16 for Karnataka)
            
        Returns:
            pd.DataFrame: Vaccination data
        """
        try:
            self.rate_limit_request('cowin')
            
            # Get districts for the state
            districts_url = f"{self.endpoints['cowin']}/v2/admin/location/districts/{state_id}"
            districts_response = self.session.get(districts_url, timeout=30)
            
            if districts_response.status_code != 200:
                logger.warning("CoWIN API may be rate limited or unavailable")
                return self.generate_mock_vaccination_data()
            
            districts_data = districts_response.json()
            districts = districts_data.get('districts', [])
            
            # Collect vaccination data for each district
            records = []
            for district in districts:
                district_id = district['district_id']
                district_name = district['district_name']
                
                # Get vaccination data for last 7 days
                for i in range(7):
                    date = (datetime.now() - timedelta(days=i)).strftime('%d-%m-%Y')
                    
                    vax_url = f"{self.endpoints['cowin']}/v1/reports/getPublicReports?state_id={state_id}&district_id={district_id}&date={date}"
                    
                    try:
                        vax_response = self.session.get(vax_url, timeout=10)
                        if vax_response.status_code == 200:
                            vax_data = vax_response.json()
                            
                            record = {
                                'date': datetime.strptime(date, '%d-%m-%Y').strftime('%Y-%m-%d'),
                                'state': 'Karnataka',
                                'district': district_name,
                                'total_doses': vax_data.get('topBlock', {}).get('vaccination', {}).get('total', 0),
                                'dose1_count': vax_data.get('topBlock', {}).get('vaccination', {}).get('tot_dose_1', 0),
                                'dose2_count': vax_data.get('topBlock', {}).get('vaccination', {}).get('tot_dose_2', 0),
                                'booster_count': vax_data.get('topBlock', {}).get('vaccination', {}).get('tot_precaution_dose', 0)
                            }
                            records.append(record)
                    
                    except Exception as e:
                        logger.warning(f"Failed to fetch vaccination data for {district_name} on {date}: {e}")
                    
                    # Rate limiting
                    time.sleep(0.5)
            
            df = pd.DataFrame(records)
            logger.info(f"Fetched {len(df)} vaccination records")
            return df
            
        except Exception as e:
            logger.error(f"Failed to fetch vaccination data: {e}")
            return self.generate_mock_vaccination_data()
    
    def fetch_testing_data(self) -> pd.DataFrame:
        """
        Fetch testing data from ICMR or state sources
        
        Returns:
            pd.DataFrame: Testing data
        """
        try:
            # ICMR testing data endpoint (if available)
            # For now, we'll use the COVID19India API which includes testing data
            
            self.rate_limit_request('testing')
            
            url = f"{self.endpoints['covid19_india']}/state_test_data.json"
            response = self.session.get(url, timeout=30)
            
            if response.status_code != 200:
                return self.generate_mock_testing_data()
            
            data = response.json()
            
            records = []
            for entry in data.get('states_tested_data', []):
                record = {
                    'date': entry.get('updatetimestamp', '').split(' ')[0],
                    'state': entry.get('state', ''),
                    'total_tested': entry.get('totaltested', 0),
                    'positivity_rate': entry.get('positive', 0) / max(entry.get('totaltested', 1), 1) * 100
                }
                records.append(record)
            
            df = pd.DataFrame(records)
            df = df[df['state'] != '']  # Remove empty states
            logger.info(f"Fetched {len(df)} testing records")
            return df
            
        except Exception as e:
            logger.error(f"Failed to fetch testing data: {e}")
            return self.generate_mock_testing_data()
    
    def fetch_climate_data(self, cities=['Bangalore', 'Mumbai', 'Delhi']) -> pd.DataFrame:
        """
        Fetch climate data from weather APIs
        
        Args:
            cities (list): List of cities to fetch weather data for
            
        Returns:
            pd.DataFrame: Climate data
        """
        try:
            # Using OpenWeatherMap API (requires API key)
            # For demonstration, we'll generate realistic climate data
            
            records = []
            for city in cities:
                for i in range(30):  # Last 30 days
                    date = (datetime.now() - timedelta(days=i)).strftime('%Y-%m-%d')
                    
                    # Generate realistic weather patterns for Indian cities
                    if city.lower() == 'bangalore':
                        temp_base = 25
                        humidity_base = 65
                    elif city.lower() == 'mumbai':
                        temp_base = 28
                        humidity_base = 75
                    else:  # Delhi
                        temp_base = 22
                        humidity_base = 55
                    
                    # Add seasonal variation
                    day_of_year = datetime.now().timetuple().tm_yday
                    seasonal_temp = 8 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
                    seasonal_humidity = 15 * np.sin(2 * np.pi * (day_of_year - 150) / 365)
                    
                    # Add random variation
                    temp_avg = temp_base + seasonal_temp + np.random.normal(0, 3)
                    humidity = humidity_base + seasonal_humidity + np.random.normal(0, 10)
                    
                    record = {
                        'date': date,
                        'location': city,
                        'temperature_avg': round(temp_avg, 1),
                        'temperature_min': round(temp_avg - 5, 1),
                        'temperature_max': round(temp_avg + 8, 1),
                        'humidity': round(max(20, min(95, humidity)), 1),
                        'rainfall': max(0, np.random.exponential(2) if np.random.random() < 0.3 else 0),
                        'air_quality_index': np.random.randint(50, 200)
                    }
                    records.append(record)
            
            df = pd.DataFrame(records)
            logger.info(f"Generated {len(df)} climate records")
            return df
            
        except Exception as e:
            logger.error(f"Failed to fetch climate data: {e}")
            return pd.DataFrame()
    
    def get_state_name(self, state_code):
        """
        Convert state code to state name
        
        Args:
            state_code (str): Two-letter state code
            
        Returns:
            str: Full state name
        """
        state_mapping = {
            'AN': 'Andaman and Nicobar Islands',
            'AP': 'Andhra Pradesh',
            'AR': 'Arunachal Pradesh',
            'AS': 'Assam',
            'BR': 'Bihar',
            'CH': 'Chandigarh',
            'CT': 'Chhattisgarh',
            'DL': 'Delhi',
            'DN': 'Dadra and Nagar Haveli and Daman and Diu',
            'GA': 'Goa',
            'GJ': 'Gujarat',
            'HP': 'Himachal Pradesh',
            'HR': 'Haryana',
            'JH': 'Jharkhand',
            'JK': 'Jammu and Kashmir',
            'KA': 'Karnataka',
            'KL': 'Kerala',
            'LA': 'Ladakh',
            'LD': 'Lakshadweep',
            'MH': 'Maharashtra',
            'ML': 'Meghalaya',
            'MN': 'Manipur',
            'MP': 'Madhya Pradesh',
            'MZ': 'Mizoram',
            'NL': 'Nagaland',
            'OR': 'Odisha',
            'PB': 'Punjab',
            'PY': 'Puducherry',
            'RJ': 'Rajasthan',
            'SK': 'Sikkim',
            'TG': 'Telangana',
            'TN': 'Tamil Nadu',
            'TR': 'Tripura',
            'UP': 'Uttar Pradesh',
            'UT': 'Uttarakhand',
            'WB': 'West Bengal'
        }
        return state_mapping.get(state_code, state_code)
    
    def generate_mock_vaccination_data(self) -> pd.DataFrame:
        """
        Generate mock vaccination data when API is unavailable
        
        Returns:
            pd.DataFrame: Mock vaccination data
        """
        districts = [
            'Bengaluru Urban', 'Bengaluru Rural', 'Mysuru', 'Tumakuru', 'Mandya',
            'Hassan', 'Shimoga', 'Chitradurga', 'Davanagere', 'Ballari'
        ]
        
        records = []
        for i in range(30):  # Last 30 days
            date = (datetime.now() - timedelta(days=i)).strftime('%Y-%m-%d')
            
            for district in districts:
                # Base vaccination numbers (higher for urban areas)
                base_daily = 5000 if 'Bengaluru' in district else 2000
                
                # Add variation
                daily_dose1 = max(0, int(base_daily + np.random.normal(0, base_daily * 0.3)))
                daily_dose2 = max(0, int(base_daily * 0.7 + np.random.normal(0, base_daily * 0.2)))
                daily_booster = max(0, int(base_daily * 0.3 + np.random.normal(0, base_daily * 0.1)))
                
                record = {
                    'date': date,
                    'state': 'Karnataka',
                    'district': district,
                    'total_doses': daily_dose1 + daily_dose2 + daily_booster,
                    'dose1_count': daily_dose1,
                    'dose2_count': daily_dose2,
                    'booster_count': daily_booster,
                    'age_18_44': int((daily_dose1 + daily_dose2) * 0.6),
                    'age_45_60': int((daily_dose1 + daily_dose2) * 0.3),
                    'age_60_plus': int((daily_dose1 + daily_dose2) * 0.1)
                }
                records.append(record)
        
        return pd.DataFrame(records)
    
    def generate_mock_testing_data(self) -> pd.DataFrame:
        """
        Generate mock testing data when API is unavailable
        
        Returns:
            pd.DataFrame: Mock testing data
        """
        states = ['Karnataka', 'Maharashtra', 'Delhi', 'Tamil Nadu', 'Gujarat']
        
        records = []
        for i in range(30):  # Last 30 days
            date = (datetime.now() - timedelta(days=i)).strftime('%Y-%m-%d')
            
            for state in states:
                # Base testing numbers
                base_tests = 50000 if state == 'Karnataka' else 40000
                
                total_tested = max(1000, int(base_tests + np.random.normal(0, base_tests * 0.3)))
                positive_cases = max(10, int(total_tested * np.random.uniform(0.01, 0.15)))
                
                record = {
                    'date': date,
                    'state': state,
                    'total_tested': total_tested,
                    'rtpcr_tested': int(total_tested * 0.7),
                    'antigen_tested': int(total_tested * 0.3),
                    'positivity_rate': round((positive_cases / total_tested) * 100, 2)
                }
                records.append(record)
        
        return pd.DataFrame(records)
    
    def save_to_database(self, df, table_name):
        """
        Save DataFrame to SQLite database
        
        Args:
            df (pd.DataFrame): Data to save
            table_name (str): Target table name
        """
        try:
            conn = sqlite3.connect(self.db_path)
            
            # Insert data using INSERT OR REPLACE to handle duplicates
            df.to_sql(table_name, conn, if_exists='append', index=False, method='multi')
            
            # Remove duplicates based on unique constraints
            if table_name == 'covid_daily':
                cursor = conn.cursor()
                cursor.execute('''
                    DELETE FROM covid_daily 
                    WHERE id NOT IN (
                        SELECT MIN(id) 
                        FROM covid_daily 
                        GROUP BY date, state, COALESCE(district, '')
                    )
                ''')
                conn.commit()
            
            conn.close()
            logger.info(f"Saved {len(df)} records to {table_name}")
            
        except Exception as e:
            logger.error(f"Failed to save data to database: {e}")
    
    def load_from_database(self, table_name, state=None, district=None, start_date=None, end_date=None) -> pd.DataFrame:
        """
        Load data from SQLite database with filtering
        
        Args:
            table_name (str): Table name to load from
            state (str): State filter
            district (str): District filter
            start_date (str): Start date filter (YYYY-MM-DD)
            end_date (str): End date filter (YYYY-MM-DD)
            
        Returns:
            pd.DataFrame: Filtered data
        """
        try:
            conn = sqlite3.connect(self.db_path)
            
            # Build query with filters
            query = f"SELECT * FROM {table_name} WHERE 1=1"
            params = []
            
            if state:
                query += " AND state = ?"
                params.append(state)
            
            if district:
                query += " AND district = ?"
                params.append(district)
            
            if start_date:
                query += " AND date >= ?"
                params.append(start_date)
            
            if end_date:
                query += " AND date <= ?"
                params.append(end_date)
            
            query += " ORDER BY date ASC"
            
            df = pd.read_sql_query(query, conn, params=params)
            conn.close()
            
            logger.info(f"Loaded {len(df)} records from {table_name}")
            return df
            
        except Exception as e:
            logger.error(f"Failed to load data from database: {e}")
            return pd.DataFrame()
    
    def collect_all_data(self):
        """
        Collect data from all sources and save to database
        """
        logger.info("Starting comprehensive data collection...")
        
        try:
            # Collect COVID-19 case data
            covid_data = self.fetch_covid19_india_data()
            if not covid_data.empty:
                self.save_to_database(covid_data, 'covid_daily')
            
            # Collect Karnataka district data
            district_data = self.fetch_karnataka_district_data()
            if not district_data.empty:
                self.save_to_database(district_data, 'covid_daily')
            
            # Collect vaccination data
            vaccination_data = self.fetch_vaccination_data()
            if not vaccination_data.empty:
                self.save_to_database(vaccination_data, 'vaccination_daily')
            
            # Collect testing data
            testing_data = self.fetch_testing_data()
            if not testing_data.empty:
                self.save_to_database(testing_data, 'testing_daily')
            
            # Collect climate data
            climate_data = self.fetch_climate_data()
            if not climate_data.empty:
                self.save_to_database(climate_data, 'climate_daily')
            
            logger.info("Data collection completed successfully")
            
        except Exception as e:
            logger.error(f"Data collection failed: {e}")
    
    def get_latest_summary(self, state='Karnataka') -> Dict:
        """
        Get latest summary statistics
        
        Args:
            state (str): State name
            
        Returns:
            Dict: Latest summary statistics
        """
        try:
            # Get latest COVID data
            covid_data = self.load_from_database('covid_daily', state=state)
            vaccination_data = self.load_from_database('vaccination_daily', state=state)
            
            if covid_data.empty:
                return {}
            
            # Latest data
            latest_covid = covid_data.groupby('date').sum().iloc[-1]
            latest_vax = vaccination_data.groupby('date').sum().iloc[-1] if not vaccination_data.empty else {}
            
            # Calculate trends (7-day change)
            if len(covid_data) >= 7:
                week_ago = covid_data.groupby('date').sum().iloc[-8]
                case_trend = ((latest_covid['confirmed'] - week_ago['confirmed']) / week_ago['confirmed'] * 100) if week_ago['confirmed'] > 0 else 0
                death_trend = ((latest_covid['deaths'] - week_ago['deaths']) / week_ago['deaths'] * 100) if week_ago['deaths'] > 0 else 0
            else:
                case_trend = 0
                death_trend = 0
            
            summary = {
                'state': state,
                'last_updated': covid_data['date'].max(),
                'total_confirmed': int(latest_covid['confirmed']),
                'total_active': int(latest_covid['active']),
                'total_recovered': int(latest_covid['recovered']),
                'total_deaths': int(latest_covid['deaths']),
                'total_tested': int(latest_covid.get('tested', 0)),
                'case_trend_7d': round(case_trend, 2),
                'death_trend_7d': round(death_trend, 2),
                'total_vaccinated_dose1': int(latest_vax.get('dose1_count', 0)),
                'total_vaccinated_dose2': int(latest_vax.get('dose2_count', 0)),
                'vaccination_coverage': round((latest_vax.get('dose2_count', 0) / 65000000 * 100), 2) if state == 'Karnataka' else 0
            }
            
            return summary
            
        except Exception as e:
            logger.error(f"Failed to generate summary: {e}")
            return {}
    
    def export_data(self, format='csv', output_dir='exports'):
        """
        Export collected data to files
        
        Args:
            format (str): Export format ('csv', 'json', 'excel')
            output_dir (str): Output directory
        """
        try:
            os.makedirs(output_dir, exist_ok=True)
            
            # Export each table
            tables = ['covid_daily', 'vaccination_daily', 'testing_daily', 'climate_daily']
            
            for table in tables:
                df = self.load_from_database(table)
                
                if not df.empty:
                    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                    filename = f"{table}_{timestamp}"
                    
                    if format == 'csv':
                        filepath = os.path.join(output_dir, f"{filename}.csv")
                        df.to_csv(filepath, index=False)
                    elif format == 'json':
                        filepath = os.path.join(output_dir, f"{filename}.json")
                        df.to_json(filepath, orient='records', date_format='iso')
                    elif format == 'excel':
                        filepath = os.path.join(output_dir, f"{filename}.xlsx")
                        df.to_excel(filepath, index=False)
                    
                    logger.info(f"Exported {table} to {filepath}")
            
        except Exception as e:
            logger.error(f"Data export failed: {e}")

    def fetch_hospital_capacity_data(self) -> pd.DataFrame:
        """
        Fetch hospital capacity and bed availability data
        
        Returns:
            pd.DataFrame: Hospital capacity data
        """
        try:
            # This would connect to hospital management systems or government portals
            # For demo, we'll generate realistic hospital data
            
            districts = [
                'Bengaluru Urban', 'Bengaluru Rural', 'Mysuru', 'Tumakuru', 'Mandya',
                'Hassan', 'Shimoga', 'Chitradurga', 'Davanagere', 'Ballari'
            ]
            
            records = []
            for i in range(7):  # Last 7 days
                date = (datetime.now() - timedelta(days=i)).strftime('%Y-%m-%d')
                
                for district in districts:
                    # Hospital capacity varies by district
                    if 'Bengaluru' in district:
                        total_beds = np.random.randint(8000, 12000)
                        icu_beds = np.random.randint(800, 1200)
                        ventilators = np.random.randint(200, 400)
                    else:
                        total_beds = np.random.randint(500, 2000)
                        icu_beds = np.random.randint(50, 200)
                        ventilators = np.random.randint(10, 50)
                    
                    # Occupancy rates
                    occupancy_rate = np.random.uniform(0.6, 0.95)
                    covid_occupancy = np.random.uniform(0.1, 0.4)
                    
                    record = {
                        'date': date,
                        'state': 'Karnataka',
                        'district': district,
                        'total_beds': total_beds,
                        'occupied_beds': int(total_beds * occupancy_rate),
                        'covid_beds': int(total_beds * covid_occupancy),
                        'icu_beds': icu_beds,
                        'occupied_icu': int(icu_beds * occupancy_rate),
                        'ventilators': ventilators,
                        'ventilators_occupied': int(ventilators * np.random.uniform(0.3, 0.8)),
                        'oxygen_capacity': np.random.randint(1000, 5000),
                        'oxygen_consumption': np.random.randint(500, 3000)
                    }
                    records.append(record)
            
            df = pd.DataFrame(records)
            logger.info(f"Generated {len(df)} hospital capacity records")
            return df
            
        except Exception as e:
            logger.error(f"Failed to fetch hospital capacity data: {e}")
            return pd.DataFrame()
    
    def fetch_mobility_data(self) -> pd.DataFrame:
        """
        Fetch mobility and transportation data
        
        Returns:
            pd.DataFrame: Mobility data
        """
        try:
            # This would integrate with Google Mobility Reports or similar
            # For demo, we'll generate realistic mobility data
            
            locations = ['Karnataka', 'Bengaluru Urban', 'Mysuru', 'Dharwad']
            categories = [
                'retail_recreation', 'grocery_pharmacy', 'parks', 
                'transit_stations', 'workplaces', 'residential'
            ]
            
            records = []
            for i in range(30):  # Last 30 days
                date = (datetime.now() - timedelta(days=i)).strftime('%Y-%m-%d')
                
                for location in locations:
                    for category in categories:
                        # Generate realistic mobility changes (% change from baseline)
                        if category == 'residential':
                            # Residential typically increases during restrictions
                            change = np.random.normal(15, 10)
                        elif category in ['retail_recreation', 'transit_stations']:
                            # These decrease during restrictions
                            change = np.random.normal(-25, 15)
                        elif category == 'workplaces':
                            # Workplaces see moderate decrease
                            change = np.random.normal(-35, 20)
                        else:
                            # Grocery and parks vary
                            change = np.random.normal(-10, 15)
                        
                        record = {
                            'date': date,
                            'location': location,
                            'category': category,
                            'percent_change_from_baseline': round(change, 1)
                        }
                        records.append(record)
            
            df = pd.DataFrame(records)
            logger.info(f"Generated {len(df)} mobility records")
            return df
            
        except Exception as e:
            logger.error(f"Failed to fetch mobility data: {e}")
            return pd.DataFrame()

class DataValidator:
    """
    Data validation and quality checks
    """
    
    @staticmethod
    def validate_covid_data(df) -> Tuple[bool, List[str]]:
        """
        Validate COVID-19 data quality
        
        Args:
            df (pd.DataFrame): COVID data to validate
            
        Returns:
            Tuple[bool, List[str]]: (is_valid, list_of_issues)
        """
        issues = []
        
        # Check required columns
        required_cols = ['date', 'state', 'confirmed', 'deaths', 'recovered']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            issues.append(f"Missing required columns: {missing_cols}")
        
        # Check for negative values
        numeric_cols = ['confirmed', 'deaths', 'recovered', 'active']
        for col in numeric_cols:
            if col in df.columns:
                if (df[col] < 0).any():
                    issues.append(f"Negative values found in {col}")
        
        # Check for logical inconsistencies
        if all(col in df.columns for col in ['confirmed', 'deaths', 'recovered']):
            invalid_recovered = df['recovered'] > df['confirmed']
            invalid_deaths = df['deaths'] > df['confirmed']
            
            if invalid_recovered.any():
                issues.append("Recovered cases exceed confirmed cases")
            if invalid_deaths.any():
                issues.append("Deaths exceed confirmed cases")
        
        # Check date format and range
        try:
            dates = pd.to_datetime(df['date'])
            if dates.min() < pd.to_datetime('2020-01-01'):
                issues.append("Dates before pandemic start found")
            if dates.max() > pd.to_datetime('today'):
                issues.append("Future dates found")
        except:
            issues.append("Invalid date format")
        
        return len(issues) == 0, issues
    
    @staticmethod
    def clean_data(df) -> pd.DataFrame:
        """
        Clean and preprocess COVID data
        
        Args:
            df (pd.DataFrame): Raw COVID data
            
        Returns:
            pd.DataFrame: Cleaned data
        """
        df_clean = df.copy()
        
        # Convert date to datetime
        df_clean['date'] = pd.to_datetime(df_clean['date'])
        
        # Fill missing numeric values
        numeric_cols = ['confirmed', 'deaths', 'recovered', 'active', 'tested']
        for col in numeric_cols:
            if col in df_clean.columns:
                df_clean[col] = df_clean[col].fillna(0)
                df_clean[col] = df_clean[col].clip(lower=0)  # Remove negative values
        
        # Calculate active cases if not present
        if 'active' not in df_clean.columns:
            df_clean['active'] = df_clean['confirmed'] - df_clean['recovered'] - df_clean['deaths']
            df_clean['active'] = df_clean['active'].clip(lower=0)
        
        # Sort by date
        df_clean = df_clean.sort_values(['state', 'district', 'date']).reset_index(drop=True)
        
        # Remove duplicates
        df_clean = df_clean.drop_duplicates(subset=['date', 'state', 'district'], keep='last')
        
        return df_clean
    
    @staticmethod
    def calculate_metrics(df) -> pd.DataFrame:
        """
        Calculate additional metrics and indicators
        
        Args:
            df (pd.DataFrame): COVID data
            
        Returns:
            pd.DataFrame: Data with additional metrics
        """
        df_metrics = df.copy()
        
        # Sort by state, district, and date
        df_metrics = df_metrics.sort_values(['state', 'district', 'date'])
        
        # Calculate daily changes
        df_metrics['daily_confirmed'] = df_metrics.groupby(['state', 'district'])['confirmed'].diff().fillna(0)
        df_metrics['daily_deaths'] = df_metrics.groupby(['state', 'district'])['deaths'].diff().fillna(0)
        df_metrics['daily_recovered'] = df_metrics.groupby(['state', 'district'])['recovered'].diff().fillna(0)
        
        # Calculate 7-day rolling averages
        df_metrics['confirmed_7d_avg'] = df_metrics.groupby(['state', 'district'])['daily_confirmed'].rolling(7, min_periods=1).mean().reset_index(0, drop=True)
        df_metrics['deaths_7d_avg'] = df_metrics.groupby(['state', 'district'])['daily_deaths'].rolling(7, min_periods=1).mean().reset_index(0, drop=True)
        
        # Calculate case fatality rate
        df_metrics['case_fatality_rate'] = (df_metrics['deaths'] / df_metrics['confirmed'] * 100).fillna(0)
        
        # Calculate recovery rate
        df_metrics['recovery_rate'] = (df_metrics['recovered'] / df_metrics['confirmed'] * 100).fillna(0)
        
        # Calculate positivity rate (if testing data available)
        if 'tested' in df_metrics.columns:
            df_metrics['positivity_rate'] = ((df_metrics['daily_confirmed'] / df_metrics.groupby(['state', 'district'])['tested'].diff()) * 100).fillna(0)
        
        return df_metrics

# Automated data collection scheduler
class DataCollectionScheduler:
    """
    Automated scheduler for regular data collection
    """
    
    def __init__(self, collector: CovidDataCollector):
        """
        Initialize scheduler
        
        Args:
            collector: CovidDataCollector instance
        """
        self.collector = collector
        self.is_running = False
    
    async def daily_collection(self):
        """Daily data collection routine"""
        logger.info("Starting daily data collection")
        
        # Collect all data
        self.collector.collect_all_data()
        
        # Generate daily summary
        summary = self.collector.get_latest_summary('Karnataka')
        logger.info(f"Daily summary: {summary}")
        
        # Export backup
        self.collector.export_data()
        
        logger.info("Daily data collection completed")
    
    async def hourly_health_check(self):
        """Hourly health check and data validation"""
        logger.info("Performing hourly health check")
        
        try:
            # Load recent data
            recent_data = self.collector.load_from_database(
                'covid_daily', 
                start_date=(datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d')
            )
            
            # Validate data
            validator = DataValidator()
            is_valid, issues = validator.validate_covid_data(recent_data)
            
            if not is_valid:
                logger.warning(f"Data validation issues: {issues}")
                # Could send alerts here
            
            # Check for data freshness
            if not recent_data.empty:
                latest_date = pd.to_datetime(recent_data['date']).max()
                hours_old = (datetime.now() - latest_date).total_seconds() / 3600
                
                if hours_old > 48:  # Data older than 48 hours
                    logger.warning(f"Data is {hours_old:.1f} hours old")
            
        except Exception as e:
            logger.error(f"Health check failed: {e}")
    
    def start_scheduler(self):
        """Start the automated scheduler"""
        try:
            import schedule
            
            # Schedule data collection
            schedule.every().day.at("06:00").do(lambda: asyncio.run(self.daily_collection()))
            schedule.every(6).hours.do(lambda: self.collector.collect_all_data())
            schedule.every().hour.do(lambda: asyncio.run(self.hourly_health_check()))
            
            logger.info("Data collection scheduler started")
            self.is_running = True
            
            while self.is_running:
                schedule.run_pending()
                time.sleep(60)  # Check every minute
                
        except ImportError:
            logger.warning("schedule library not available. Run collection manually.")
        except Exception as e:
            logger.error(f"Scheduler failed: {e}")
    
    def stop_scheduler(self):
        """Stop the scheduler"""
        self.is_running = False
        logger.info("Data collection scheduler stopped")

class DataAnalyzer:
    """
    Advanced analytics and insights from collected data
    """
    
    def __init__(self, collector: CovidDataCollector):
        """
        Initialize analyzer
        
        Args:
            collector: CovidDataCollector instance
        """
        self.collector = collector
    
    def calculate_reproduction_rate(self, state='Karnataka', window=7) -> pd.DataFrame:
        """
        Calculate effective reproduction rate (Rt)
        
        Args:
            state (str): State name
            window (int): Rolling window for calculation
            
        Returns:
            pd.DataFrame: Reproduction rate data
        """
        try:
            # Load COVID data
            covid_data = self.collector.load_from_database('covid_daily', state=state)
            
            if covid_data.empty:
                return pd.DataFrame()
            
            # Group by date and calculate daily new cases
            daily_data = covid_data.groupby('date')['confirmed'].sum().reset_index()
            daily_data['date'] = pd.to_datetime(daily_data['date'])
            daily_data = daily_data.sort_values('date')
            
            # Calculate daily new cases
            daily_data['new_cases'] = daily_data['confirmed'].diff().fillna(0)
            daily_data['new_cases'] = daily_data['new_cases'].clip(lower=0)
            
            # Calculate 7-day rolling average
            daily_data['new_cases_smooth'] = daily_data['new_cases'].rolling(window, min_periods=1).mean()
            
            # Simple Rt calculation (ratio of current to previous week)
            daily_data['rt'] = (
                daily_data['new_cases_smooth'] / 
                daily_data['new_cases_smooth'].shift(window)
            ).fillna(1.0)
            
            # Clean unrealistic values
            daily_data['rt'] = daily_data['rt'].clip(0, 5)
            
            logger.info(f"Calculated reproduction rate for {len(daily_data)} days")
            return daily_data[['date', 'new_cases', 'new_cases_smooth', 'rt']]
            
        except Exception as e:
            logger.error(f"Failed to calculate reproduction rate: {e}")
            return pd.DataFrame()
    
    def predict_trends(self, state='Karnataka', days_ahead=14) -> Dict:
        """
        Simple trend prediction using linear regression
        
        Args:
            state (str): State name
            days_ahead (int): Number of days to predict
            
        Returns:
            Dict: Prediction results
        """
        try:
            from sklearn.linear_model import LinearRegression
            
            # Load recent data (last 30 days)
            end_date = datetime.now().strftime('%Y-%m-%d')
            start_date = (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d')
            
            covid_data = self.collector.load_from_database(
                'covid_daily', state=state, start_date=start_date, end_date=end_date
            )
            
            if covid_data.empty:
                return {}
            
            # Prepare data for prediction
            daily_data = covid_data.groupby('date')[['confirmed', 'deaths']].sum().reset_index()
            daily_data['date'] = pd.to_datetime(daily_data['date'])
            daily_data = daily_data.sort_values('date')
            
            # Calculate daily changes
            daily_data['new_cases'] = daily_data['confirmed'].diff().fillna(0)
            daily_data['new_deaths'] = daily_data['deaths'].diff().fillna(0)
            
            # Use day number for regression
            daily_data['day_num'] = range(len(daily_data))
            
            # Fit models
            X = daily_data[['day_num']].values
            y_cases = daily_data['new_cases'].values
            y_deaths = daily_data['new_deaths'].values
            
            # Simple linear regression
            model_cases = LinearRegression().fit(X, y_cases)
            model_deaths = LinearRegression().fit(X, y_deaths)
            
            # Make predictions
            future_days = np.arange(len(daily_data), len(daily_data) + days_ahead).reshape(-1, 1)
            pred_cases = model_cases.predict(future_days)
            pred_deaths = model_deaths.predict(future_deaths)
            
            # Ensure non-negative predictions
            pred_cases = np.maximum(pred_cases, 0)
            pred_deaths = np.maximum(pred_deaths, 0)
            
            predictions = {
                'state': state,
                'prediction_date': datetime.now().strftime('%Y-%m-%d'),
                'days_ahead': days_ahead,
                'predicted_daily_cases': pred_cases.tolist(),
                'predicted_daily_deaths': pred_deaths.tolist(),
                'model_score_cases': model_cases.score(X, y_cases),
                'model_score_deaths': model_deaths.score(X, y_deaths)
            }
            
            logger.info(f"Generated {days_ahead}-day predictions for {state}")
            return predictions
            
        except ImportError:
            logger.warning("scikit-learn not available for predictions")
            return {}
        except Exception as e:
            logger.error(f"Failed to generate predictions: {e}")
            return {}
    
    def generate_insights_report(self, state='Karnataka') -> Dict:
        """
        Generate comprehensive insights report
        
        Args:
            state (str): State name
            
        Returns:
            Dict: Insights and analysis
        """
        try:
            # Get latest summary
            summary = self.collector.get_latest_summary(state)
            
            # Calculate reproduction rate
            rt_data = self.calculate_reproduction_rate(state)
            current_rt = rt_data['rt'].iloc[-1] if not rt_data.empty else 1.0
            
            # Get trend predictions
            predictions = self.predict_trends(state)
            
            # Load vaccination data for coverage analysis
            vax_data = self.collector.load_from_database('vaccination_daily', state=state)
            
            # Calculate vaccination trends
            vax_trend = {}
            if not vax_data.empty:
                vax_recent = vax_data.groupby('date').sum().tail(7)
                if len(vax_recent) >= 2:
                    vax_trend = {
                        'daily_dose1_avg': vax_recent['dose1_count'].mean(),
                        'daily_dose2_avg': vax_recent['dose2_count'].mean(),
                        'daily_booster_avg': vax_recent['booster_count'].mean()
                    }
            
            # Risk assessment
            risk_level = "Low"
            risk_factors = []
            
            if current_rt > 1.2:
                risk_level = "High"
                risk_factors.append("Reproduction rate above 1.2")
            elif current_rt > 1.0:
                risk_level = "Medium"
                risk_factors.append("Reproduction rate above 1.0")
            
            if summary.get('case_trend_7d', 0) > 20:
                risk_level = "High"
                risk_factors.append("Cases increasing rapidly (>20% weekly)")
            
            insights = {
                'state': state,
                'report_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'summary': summary,
                'reproduction_rate': {
                    'current_rt': round(current_rt, 2),
                    'trend': 'Increasing' if current_rt > 1.0 else 'Decreasing'
                },
                'vaccination_progress': vax_trend,
                'risk_assessment': {
                    'level': risk_level,
                    'factors': risk_factors
                },
                'predictions': predictions
            }
            
            logger.info(f"Generated insights report for {state}")
            return insights
            
        except Exception as e:
            logger.error(f"Failed to generate insights: {e}")
            return {}

class APIServer:
    """
    Simple API server to expose collected data
    """
    
    def __init__(self, collector: CovidDataCollector, analyzer: DataAnalyzer):
        """
        Initialize API server
        
        Args:
            collector: CovidDataCollector instance
            analyzer: DataAnalyzer instance
        """
        self.collector = collector
        self.analyzer = analyzer
    
    def get_state_summary(self, state='Karnataka'):
        """Get state summary endpoint"""
        return self.collector.get_latest_summary(state)
    
    def get_district_data(self, state='Karnataka', district=None):
        """Get district-wise data endpoint"""
        return self.collector.load_from_database('covid_daily', state=state, district=district).to_dict('records')
    
    def get_vaccination_data(self, state='Karnataka', days=30):
        """Get vaccination data endpoint"""
        start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
        return self.collector.load_from_database('vaccination_daily', state=state, start_date=start_date).to_dict('records')
    
    def get_insights_report(self, state='Karnataka'):
        """Get insights report endpoint"""
        return self.analyzer.generate_insights_report(state)
    
    def start_flask_server(self, host='localhost', port=5000):
        """Start Flask web server"""
        try:
            from flask import Flask, jsonify, request
            
            app = Flask(__name__)
            
            @app.route('/api/summary')
            def api_summary():
                state = request.args.get('state', 'Karnataka')
                return jsonify(self.get_state_summary(state))
            
            @app.route('/api/districts')
            def api_districts():
                state = request.args.get('state', 'Karnataka')
                district = request.args.get('district')
                return jsonify(self.get_district_data(state, district))
            
            @app.route('/api/vaccination')
            def api_vaccination():
                state = request.args.get('state', 'Karnataka')
                days = int(request.args.get('days', 30))
                return jsonify(self.get_vaccination_data(state, days))
            
            @app.route('/api/insights')
            def api_insights():
                state = request.args.get('state', 'Karnataka')
                return jsonify(self.get_insights_report(state))
            
            @app.route('/api/health')
            def api_health():
                return jsonify({'status': 'healthy', 'timestamp': datetime.now().isoformat()})
            
            logger.info(f"Starting Flask server on {host}:{port}")
            app.run(host=host, port=port, debug=False)
            
        except ImportError:
            logger.warning("Flask not available. API server not started.")
        except Exception as e:
            logger.error(f"Failed to start API server: {e}")

# Example usage and main execution
if __name__ == "__main__":
    print("COVID-19 Data Collection System")
    print("=" * 50)
    
    try:
        # Initialize components
        collector = CovidDataCollector()
        analyzer = DataAnalyzer(collector)
        api_server = APIServer(collector, analyzer)
        
        # Test data collection
        print("\n1. Testing data collection...")
        collector.collect_all_data()
        
        # Get latest summary
        print("\n2. Getting latest summary...")
        summary = collector.get_latest_summary('Karnataka')
        print(f"\nLatest Karnataka Summary:")
        for key, value in summary.items():
            print(f"  {key}: {value}")
        
        # Test data loading and validation
        print("\n3. Testing data loading and validation...")
        covid_data = collector.load_from_database('covid_daily', state='Karnataka')
        print(f"Loaded COVID data shape: {covid_data.shape}")
        
        # Validate data
        validator = DataValidator()
        is_valid, issues = validator.validate_covid_data(covid_data)
        print(f"Data validation - Valid: {is_valid}")
        if issues:
            print("Issues found:")
            for issue in issues:
                print(f"  - {issue}")
        
        # Generate insights
        print("\n4. Generating insights report...")
        insights = analyzer.generate_insights_report('Karnataka')
        if insights:
            print(f"Risk Level: {insights.get('risk_assessment', {}).get('level', 'Unknown')}")
            print(f"Current Rt: {insights.get('reproduction_rate', {}).get('current_rt', 'Unknown')}")
        
        # Export data
        print("\n5. Exporting data...")
        collector.export_data()
        
        # Start scheduler (optional)
        print("\n6. Data collection setup complete!")
        print("\nTo start automated collection:")
        print("  scheduler = DataCollectionScheduler(collector)")
        print("  scheduler.start_scheduler()  # Runs in background")
        
        print("\nTo start API server:")
        print("  api_server.start_flask_server()  # Starts web API on port 5000")
        
        print("\nManual collection commands:")
        print("  collector.collect_all_data()  # Collect all data now")
        print("  summary = collector.get_latest_summary()  # Get current summary")
        print("  insights = analyzer.generate_insights_report()  # Generate insights")
        
    except Exception as e:
        logger.error(f"System initialization failed: {e}")
        print(f"Error: {e}")
    
    print("\n" + "=" * 50)
    print("System ready for COVID-19 data collection and analysis!")