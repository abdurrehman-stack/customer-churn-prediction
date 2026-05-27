# run.py - Fixed version
import os
import warnings
warnings.filterwarnings('ignore')

# Create necessary directories
os.makedirs('models', exist_ok=True)
os.makedirs('reports', exist_ok=True)

if __name__ == "__main__":
    print("=" * 60)
    print("TEYZIX CORE - Customer Churn Prediction System")
    print("=" * 60)
    
    # Run initial training to create model file
    print("\nInitializing system and training models...")
    
    from data_loader import DataLoader
    from model_training import ModelTrainer
    
    try:
        # Load and train
        data_loader = DataLoader('WA_Fn-UseC_-Telco-Customer-Churn.csv')
        data_loader.load_data()
        X_train, X_test, y_train, y_test = data_loader.get_train_test_split()
        
        print(f"\nTraining data shape: {X_train.shape}")
        print(f"Testing data shape: {X_test.shape}")
        print(f"Features: {X_train.columns.tolist()}")
        
        model_trainer = ModelTrainer()
        model_trainer.train_models(X_train, y_train)
        results = model_trainer.evaluate_models(X_test, y_test)
        
        print("\n" + "=" * 60)
        print("📊 Model Performance Summary:")
        print("=" * 60)
        print(results.round(4))
        
        # Save model
        model_trainer.save_model()
        
        # Show top features
        importance = model_trainer.get_feature_importance(8)
        if importance is not None:
            print("\n" + "=" * 60)
            print("🔑 Top 8 Most Important Features for Churn Prediction:")
            print("=" * 60)
            for i, row in importance.iterrows():
                print(f"   {i+1}. {row['Feature']}: {row['Importance']:.4f}")
        
        print("\n" + "=" * 60)
        print("✅ System ready!")
        print("=" * 60)
        print("\n🚀 To start the dashboard, run:")
        print("   streamlit run app.py")
        print("\n📋 Or run the simple app:")
        print("   streamlit run simple_churn_app.py")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        print("\n📝 Troubleshooting steps:")
        print("1. Make sure the CSV file exists in the current directory")
        print("2. Check if the file name is exactly: WA_Fn-UseC_-Telco-Customer-Churn.csv")
        print("3. Run: pip install pandas numpy scikit-learn xgboost lightgbm joblib")
        print("4. Then try again: python run.py")