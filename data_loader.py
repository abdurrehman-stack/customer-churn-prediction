# data_loader.py - Fixed
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class DataLoader:
    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None
        self.scaler = StandardScaler()
        self.encoders = {}
        
    def load_data(self):
        """Load and initial clean the data"""
        self.df = pd.read_csv(self.file_path)
        print(f"Data loaded: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
        
        # Clean TotalCharges column
        self.df['TotalCharges'] = pd.to_numeric(self.df['TotalCharges'], errors='coerce')
        self.df['TotalCharges'].fillna(self.df['MonthlyCharges'], inplace=True)
        
        # Drop customerID (not useful for prediction)
        if 'customerID' in self.df.columns:
            self.df.drop('customerID', axis=1, inplace=True)
        
        return self.df
    
    def create_features(self, df=None):
        """Create additional features from existing data"""
        if df is None:
            df = self.df
            
        # Create copy to avoid warnings
        df = df.copy()
        
        # Average monthly charges over tenure
        df['AvgMonthlyCharges'] = df['TotalCharges'] / (df['tenure'] + 1)
        
        # High charges indicator
        df['HighMonthlyCharge'] = (df['MonthlyCharges'] > df['MonthlyCharges'].median()).astype(int)
        
        # Service count (number of additional services)
        service_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                       'TechSupport', 'StreamingTV', 'StreamingMovies']
        available_services = [col for col in service_cols if col in df.columns]
        df['ServiceCount'] = df[available_services].apply(lambda x: (x == 'Yes').sum(), axis=1) if available_services else 0
        
        # No internet service indicator
        if 'InternetService' in df.columns:
            df['NoInternetService'] = (df['InternetService'] == 'No').astype(int)
        else:
            df['NoInternetService'] = 0
        
        # Senior with partner (vulnerable segment)
        if 'SeniorCitizen' in df.columns and 'Partner' in df.columns:
            df['SeniorWithPartner'] = ((df['SeniorCitizen'] == 1) & (df['Partner'] == 'Yes')).astype(int)
        else:
            df['SeniorWithPartner'] = 0
        
        return df
    
    def preprocess(self, df=None):
        """Encode categorical variables and scale numerical features"""
        if df is None:
            df = self.df
            
        df = self.create_features(df)
        
        # Define columns that should exist
        categorical_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
                           'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                           'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
                           'PaperlessBilling', 'PaymentMethod']
        
        numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'AvgMonthlyCharges', 
                         'ServiceCount', 'SeniorCitizen', 'HighMonthlyCharge', 
                         'NoInternetService', 'SeniorWithPartner']
        
        # Filter to columns that actually exist
        categorical_cols = [col for col in categorical_cols if col in df.columns]
        numerical_cols = [col for col in numerical_cols if col in df.columns]
        
        # Encode categorical variables
        df_encoded = df.copy()
        for col in categorical_cols:
            if col not in self.encoders:
                self.encoders[col] = LabelEncoder()
                df_encoded[col] = self.encoders[col].fit_transform(df_encoded[col].astype(str))
            else:
                df_encoded[col] = self.encoders[col].transform(df_encoded[col].astype(str))
        
        # Select final features
        feature_cols = numerical_cols + categorical_cols
        feature_cols = [col for col in feature_cols if col in df_encoded.columns]
        
        X = df_encoded[feature_cols]
        
        # Handle target variable
        if 'Churn' in df_encoded.columns:
            y = df_encoded['Churn'].map({'Yes': 1, 'No': 0})
        else:
            y = None
        
        # Scale numerical features
        numerical_present = [col for col in numerical_cols if col in X.columns]
        if numerical_present:
            X[numerical_present] = self.scaler.fit_transform(X[numerical_present])
        
        return X, y, feature_cols
    
    def get_train_test_split(self, test_size=0.2, random_state=42):
        """Get train/test split"""
        X, y, _ = self.preprocess()
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)