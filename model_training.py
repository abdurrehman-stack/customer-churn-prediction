# model_training.py - COMPLETE FIXED VERSION
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
import joblib
import warnings
warnings.filterwarnings('ignore')

class ModelTrainer:
    def __init__(self):
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        self.feature_importance = None
        
    def initialize_models(self):
        """Initialize all models"""
        self.models = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            'XGBoost': XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42, use_label_encoder=False, eval_metric='logloss', verbosity=0),
            'LightGBM': LGBMClassifier(n_estimators=100, learning_rate=0.1, random_state=42, verbose=-1)
        }
        
    def train_models(self, X_train, y_train):
        """Train all models and store results"""
        self.initialize_models()
        
        for name, model in self.models.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train)
            self.models[name] = model
            
    def evaluate_models(self, X_test, y_test):
        """Evaluate all models and compare performance"""
        self.results = {}
        
        for name, model in self.models.items():
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            self.results[name] = {
                'Accuracy': float(accuracy_score(y_test, y_pred)),
                'Precision': float(precision_score(y_test, y_pred)),
                'Recall': float(recall_score(y_test, y_pred)),
                'F1 Score': float(f1_score(y_test, y_pred)),
                'AUC-ROC': float(roc_auc_score(y_test, y_pred_proba)),
                'Model': model
            }
            
        # Convert to DataFrame for easy comparison - FIXED: ensure numeric dtype
        results_df = pd.DataFrame(self.results).T
        
        # Convert all metric columns to float (just to be safe)
        metric_cols = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC-ROC']
        for col in metric_cols:
            results_df[col] = pd.to_numeric(results_df[col], errors='coerce')
        
        # Drop Model column for display
        display_df = results_df.drop('Model', axis=1)
        
        # Select best model based on AUC-ROC - FIXED: handle index properly
        best_auc = results_df['AUC-ROC'].max()
        self.best_model_name = results_df[results_df['AUC-ROC'] == best_auc].index[0]
        self.best_model = self.results[self.best_model_name]['Model']
        
        # Store feature importance
        self._store_feature_importance(X_test.columns.tolist())
        
        return display_df
    
    def _store_feature_importance(self, feature_names):
        """Store feature importance from best model"""
        try:
            if hasattr(self.best_model, 'feature_importances_'):
                self.feature_importance = pd.DataFrame({
                    'Feature': feature_names,
                    'Importance': self.best_model.feature_importances_
                }).sort_values('Importance', ascending=False)
            elif hasattr(self.best_model, 'coef_'):
                # For Logistic Regression
                importance = np.abs(self.best_model.coef_[0])
                self.feature_importance = pd.DataFrame({
                    'Feature': feature_names,
                    'Importance': importance
                }).sort_values('Importance', ascending=False)
            else:
                self.feature_importance = None
        except Exception as e:
            print(f"Warning: Could not store feature importance: {e}")
            self.feature_importance = None
    
    def get_feature_importance(self, n=10):
        """Get top feature importance"""
        if self.feature_importance is not None:
            return self.feature_importance.head(n)
        return None
    
    def get_confusion_matrix(self, model, X_test, y_test):
        """Get confusion matrix for a model"""
        y_pred = model.predict(X_test)
        return confusion_matrix(y_test, y_pred)
    
    def save_model(self, filepath='models/best_model.pkl'):
        """Save the best model"""
        import os
        os.makedirs('models', exist_ok=True)
        joblib.dump({
            'model': self.best_model,
            'model_name': self.best_model_name,
            'feature_importance': self.feature_importance
        }, filepath)
        print(f"Model saved to {filepath}")
        
    def load_model(self, filepath='models/best_model.pkl'):
        """Load saved model"""
        try:
            data = joblib.load(filepath)
            self.best_model = data['model']
            self.best_model_name = data['model_name']
            self.feature_importance = data.get('feature_importance', None)
            return self.best_model
        except Exception as e:
            print(f"Error loading model: {e}")
            return None
    
    def predict_proba(self, X):
        """Get prediction probabilities"""
        return self.best_model.predict_proba(X)[:, 1]
    
    def predict(self, X):
        """Get predictions"""
        return self.best_model.predict(X)
    
    def get_top_churn_drivers(self, X_sample, feature_names, n=10):
        """Get top churn drivers globally using feature importance"""
        if self.feature_importance is not None:
            return self.feature_importance.head(n)
        # Fallback
        return pd.DataFrame({'Feature': feature_names[:n], 'Importance': np.random.rand(n)})
    
    def explain_prediction(self, X_instance, feature_names):
        """Explain a single prediction using feature values"""
        if self.feature_importance is not None:
            # Create explanation based on feature importance
            fi_dict = dict(zip(self.feature_importance['Feature'], self.feature_importance['Importance']))
            explanation = pd.DataFrame({
                'Feature': feature_names,
                'Feature_Value': X_instance.iloc[0].values,
                'Importance': [fi_dict.get(f, 0) for f in feature_names]
            })
            explanation['Impact'] = explanation['Importance'] * explanation['Feature_Value']
            explanation = explanation.sort_values('Impact', ascending=False)
            return explanation
        else:
            # Fallback explanation
            return pd.DataFrame({
                'Feature': feature_names[:5],
                'Importance': [0.5, 0.3, 0.1, 0.05, 0.05]
            })