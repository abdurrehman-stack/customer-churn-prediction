# prediction_pipeline.py
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sqlite3
import json
from data_loader import DataLoader
from model_training import ModelTrainer
import warnings
warnings.filterwarnings('ignore')

class WeeklyScoringPipeline:
    def __init__(self, db_path='churn_predictions.db'):
        self.db_path = db_path
        self.data_loader = None
        self.model_trainer = None
        self.init_database()
        
    def init_database(self):
        """Initialize SQLite database for storing predictions"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create predictions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS weekly_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_id TEXT,
                prediction_date DATE,
                churn_probability REAL,
                risk_level TEXT,
                top_reason TEXT,
                intervention TEXT,
                model_version TEXT,
                features_used TEXT
            )
        ''')
        
        # Create historical scores table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS historical_scores (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                week_start DATE,
                avg_churn_probability REAL,
                high_risk_count INTEGER,
                medium_risk_count INTEGER,
                low_risk_count INTEGER,
                total_customers INTEGER
            )
        ''')
        
        conn.commit()
        conn.close()
        
    def load_data_and_model(self, data_path, model_path='models/best_model.pkl'):
        """Load data and trained model"""
        self.data_loader = DataLoader(data_path)
        self.data_loader.load_data()
        
        self.model_trainer = ModelTrainer()
        self.model_trainer.load_model(model_path)
        
        # Get preprocessed features
        X, _, feature_cols = self.data_loader.preprocess()
        return X, feature_cols
    
    def assign_risk_level(self, probability):
        """Assign risk level based on churn probability"""
        if probability >= 0.7:
            return 'HIGH'
        elif probability >= 0.4:
            return 'MEDIUM'
        else:
            return 'LOW'
    
    def generate_intervention(self, probability, top_reason):
        """Generate actionable intervention based on risk and reason"""
        interventions = {
            'Contract_Month-to-month': 'Offer annual contract with 10% discount',
            'tenure': 'Loyalty program enrollment with rewards',
            'MonthlyCharges': 'Bill analysis and personalized plan optimization',
            'TechSupport_No': 'Free tech support trial for 3 months',
            'OnlineSecurity_No': 'Complimentary security suite for 6 months',
            'PaperlessBilling': 'Eco-friendly discount of $5/month',
            'PaymentMethod_Electronic check': 'Switch to autopay for $10 credit',
            'InternetService_Fiber optic': 'Speed upgrade promo at same price',
            'StreamingTV_No': 'Free streaming add-on for 2 months'
        }
        
        # Find matching intervention
        for key, intervention in interventions.items():
            if key in top_reason:
                return intervention
        
        if probability >= 0.7:
            return 'Priority call from retention specialist within 24 hours'
        elif probability >= 0.4:
            return 'Personalized email with special offer'
        else:
            return 'Monitor and send satisfaction survey'
    
    def get_top_churn_reasons(self, X_instance, feature_names, model_trainer, n=3):
        """Get top reasons for churn for a specific customer"""
        if model_trainer.explainer is None:
            # Create a sample of data for explainer if not initialized
            X_sample = X_instance[:100] if len(X_instance) > 100 else X_instance
            model_trainer.init_shap_explainer(X_sample)
        
        explanation = model_trainer.explain_prediction(X_instance, feature_names)
        top_reasons = explanation.head(n)['Feature'].tolist()
        return top_reasons, explanation.head(n)
    
    def score_customers(self, X, feature_cols, original_df):
        """Score all customers and generate interventions"""
        # Get predictions
        probabilities = self.model_trainer.predict_proba(X)
        
        results = []
        for idx, prob in enumerate(probabilities):
            # Get top reasons for this customer
            X_instance = X.iloc[idx:idx+1]
            try:
                top_reasons, _ = self.get_top_churn_reasons(X_instance, feature_cols, self.model_trainer, n=2)
                top_reason_str = ', '.join(top_reasons)
            except:
                top_reason_str = "General churn risk factors"
            
            risk_level = self.assign_risk_level(prob)
            intervention = self.generate_intervention(prob, top_reason_str)
            
            # Get customer ID if available
            customer_id = original_df.iloc[idx].get('customerID', f'CUST_{idx}') if original_df is not None else f'CUST_{idx}'
            
            results.append({
                'customer_id': customer_id,
                'churn_probability': prob,
                'risk_level': risk_level,
                'top_reasons': top_reason_str,
                'intervention': intervention
            })
        
        return pd.DataFrame(results)
    
    def run_weekly_scoring(self, data_path, model_path='models/best_model.pkl', save_to_db=True):
        """Run complete weekly scoring pipeline"""
        print("=" * 60)
        print("WEEKLY CHURN PREDICTION SCORING PIPELINE")
        print(f"Run Date: {datetime.now().strftime('%Y-%m-%d')}")
        print("=" * 60)
        
        # Load data and model
        X, feature_cols = self.load_data_and_model(data_path, model_path)
        original_df = self.data_loader.df
        
        # Score all customers
        print("\n[1/3] Scoring customers...")
        results_df = self.score_customers(X, feature_cols, original_df)
        
        # Generate summary statistics
        print("\n[2/3] Generating summary...")
        summary = {
            'total_customers': len(results_df),
            'high_risk': len(results_df[results_df['risk_level'] == 'HIGH']),
            'medium_risk': len(results_df[results_df['risk_level'] == 'MEDIUM']),
            'low_risk': len(results_df[results_df['risk_level'] == 'LOW']),
            'avg_churn_probability': results_df['churn_probability'].mean(),
            'high_risk_percentage': (len(results_df[results_df['risk_level'] == 'HIGH']) / len(results_df)) * 100
        }
        
        print(f"   Total Customers: {summary['total_customers']}")
        print(f"   HIGH Risk: {summary['high_risk']} ({summary['high_risk_percentage']:.1f}%)")
        print(f"   MEDIUM Risk: {summary['medium_risk']}")
        print(f"   LOW Risk: {summary['low_risk']}")
        print(f"   Avg Churn Probability: {summary['avg_churn_probability']:.3f}")
        
        # Save to database
        if save_to_db:
            print("\n[3/3] Saving to database...")
            self.save_predictions_to_db(results_df)
            self.save_historical_summary(summary)
        
        # Generate call list for high-risk customers
        call_list = results_df[results_df['risk_level'] == 'HIGH'].sort_values('churn_probability', ascending=False)
        call_list = call_list.head(20)  # Top 20 high-risk customers
        
        print(f"\n   Call list generated: {len(call_list)} high-risk customers")
        
        return results_df, summary, call_list
    
    def save_predictions_to_db(self, results_df):
        """Save predictions to database"""
        conn = sqlite3.connect(self.db_path)
        prediction_date = datetime.now().date()
        
        for _, row in results_df.iterrows():
            conn.execute('''
                INSERT INTO weekly_predictions 
                (customer_id, prediction_date, churn_probability, risk_level, top_reason, intervention, model_version)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                row['customer_id'], prediction_date, row['churn_probability'],
                row['risk_level'], row['top_reasons'], row['intervention'], 'v1.0'
            ))
        
        conn.commit()
        conn.close()
        
    def save_historical_summary(self, summary):
        """Save weekly summary to database"""
        conn = sqlite3.connect(self.db_path)
        week_start = datetime.now().date() - timedelta(days=datetime.now().weekday())
        
        conn.execute('''
            INSERT INTO historical_scores 
            (week_start, avg_churn_probability, high_risk_count, medium_risk_count, low_risk_count, total_customers)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (
            week_start, summary['avg_churn_probability'], summary['high_risk'],
            summary['medium_risk'], summary['low_risk'], summary['total_customers']
        ))
        
        conn.commit()
        conn.close()
    
    def get_historical_trends(self):
        """Get historical scoring trends"""
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query("SELECT * FROM historical_scores ORDER BY week_start", conn)
        conn.close()
        return df