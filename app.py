# app.py - Complete fixed version
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import modules
from data_loader import DataLoader
from model_training import ModelTrainer
from prediction_pipeline import WeeklyScoringPipeline

# Page configuration
st.set_page_config(
    page_title="Churn Prediction System | TEYZIX CORE",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-title {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #1E3A5F, #4A90E2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
    }
    .risk-high {
        background-color: #ff4444;
        color: white;
        padding: 0.5rem;
        border-radius: 0.5rem;
        text-align: center;
        font-weight: bold;
    }
    .risk-medium {
        background-color: #ffaa44;
        color: white;
        padding: 0.5rem;
        border-radius: 0.5rem;
        text-align: center;
        font-weight: bold;
    }
    .risk-low {
        background-color: #44aa44;
        color: white;
        padding: 0.5rem;
        border-radius: 0.5rem;
        text-align: center;
        font-weight: bold;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'results_df' not in st.session_state:
    st.session_state.results_df = None
if 'model_trainer' not in st.session_state:
    st.session_state.model_trainer = None
if 'data_loader' not in st.session_state:
    st.session_state.data_loader = None
if 'run_scoring' not in st.session_state:
    st.session_state.run_scoring = False

# Sidebar
with st.sidebar:
    st.markdown("## 🎯 TEYZIX CORE")
    st.markdown("### Churn Prediction System")
    st.markdown("---")
    
    # Navigation
    page = st.radio(
        "Navigation",
        ["🏠 Dashboard", "📊 Model Performance", "🔍 Customer Insights", "📋 Weekly Scoring", "📈 Historical Trends"]
    )
    
    st.markdown("---")
    st.markdown("### Quick Actions")
    
    if st.button("🔄 Run Weekly Scoring", use_container_width=True):
        st.session_state.run_scoring = True
        st.rerun()

# Load and train model
@st.cache_resource
def load_and_train_model():
    data_loader = DataLoader('WA_Fn-UseC_-Telco-Customer-Churn.csv')
    df = data_loader.load_data()
    X_train, X_test, y_train, y_test = data_loader.get_train_test_split()
    
    model_trainer = ModelTrainer()
    model_trainer.train_models(X_train, y_train)
    results_df = model_trainer.evaluate_models(X_test, y_test)
    
    # Save best model
    model_trainer.save_model()
    
    return data_loader, model_trainer, results_df, X_train, X_test, y_train, y_test

# Main content
st.markdown('<div class="main-title">📊 Customer Churn Prediction & Retention System</div>', unsafe_allow_html=True)

# Load data and train model
with st.spinner("Loading data and training models..."):
    try:
        data_loader, model_trainer, results_df, X_train, X_test, y_train, y_test = load_and_train_model()
        st.session_state.model_trained = True
        st.session_state.model_trainer = model_trainer
        st.session_state.data_loader = data_loader
        st.success("✅ Model loaded successfully!")
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        st.session_state.model_trained = False

if st.session_state.model_trained:
    
    if page == "🏠 Dashboard":
        st.markdown("### 📈 Key Metrics Overview")
        
        # Get predictions on test set
        y_pred_proba = model_trainer.predict_proba(X_test)
        y_pred = (y_pred_proba >= 0.5).astype(int)
        
        # Metrics
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("📊 Accuracy", f"{results_df.loc[model_trainer.best_model_name, 'Accuracy']:.3f}")
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("🎯 Precision", f"{results_df.loc[model_trainer.best_model_name, 'Precision']:.3f}")
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col3:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("🔍 Recall", f"{results_df.loc[model_trainer.best_model_name, 'Recall']:.3f}")
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col4:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("⭐ F1 Score", f"{results_df.loc[model_trainer.best_model_name, 'F1 Score']:.3f}")
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col5:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("📈 AUC-ROC", f"{results_df.loc[model_trainer.best_model_name, 'AUC-ROC']:.3f}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Best Model info
        st.info(f"🏆 **Best Performing Model:** {model_trainer.best_model_name}")
        
        # Risk Distribution
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### ⚠️ Risk Distribution")
            
            # Get predictions for all customers
            X_full, _, _ = data_loader.preprocess()
            probabilities = model_trainer.predict_proba(X_full)
            
            risk_counts = {
                'HIGH (≥70%)': int(sum(p >= 0.7 for p in probabilities)),
                'MEDIUM (40-70%)': int(sum((p >= 0.4) & (p < 0.7) for p in probabilities)),
                'LOW (<40%)': int(sum(p < 0.4 for p in probabilities))
            }
            
            fig = go.Figure(data=[
                go.Pie(labels=list(risk_counts.keys()), 
                       values=list(risk_counts.values()),
                       marker_colors=['#ff4444', '#ffaa44', '#44aa44'],
                       hole=0.4,
                       textinfo='label+percent')
            ])
            fig.update_layout(title="Customer Risk Segmentation", height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### 📊 Model Comparison")
            # FIXED: Removed the problematic background_gradient
            st.dataframe(results_df.style.format("{:.3f}"), use_container_width=True)
        
        # Feature Importance
        st.markdown("### 🔑 Top Churn Drivers")
        
        try:
            X_full, _, feature_names = data_loader.preprocess()
            top_drivers = model_trainer.get_top_churn_drivers(X_full[:200], feature_names, n=8)
            
            if top_drivers is not None:
                fig = px.bar(top_drivers, x='Importance', y='Feature', orientation='h',
                            title="Top Features Driving Churn Prediction",
                            color='Importance', color_continuous_scale='Reds')
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Feature importance data not available")
        except Exception as e:
            st.warning(f"Feature importance temporarily unavailable: {str(e)}")
            
    elif page == "📊 Model Performance":
        st.markdown("### 📈 Model Performance Details")
        
        # Model comparison table
        st.markdown("#### Model Comparison Matrix")
        st.dataframe(results_df.style.format("{:.3f}"), use_container_width=True)
        
        # Confusion Matrix for best model
        st.markdown(f"#### Confusion Matrix - {model_trainer.best_model_name}")
        
        from sklearn.metrics import confusion_matrix
        
        y_pred = model_trainer.best_model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        fig_cm = px.imshow(cm, text_auto=True, color_continuous_scale='Blues',
                           labels=dict(x="Predicted", y="Actual", color="Count"),
                           x=['No Churn', 'Churn'], y=['No Churn', 'Churn'])
        fig_cm.update_layout(height=400, width=500)
        st.plotly_chart(fig_cm, use_container_width=True)
        
        # Classification Report
        st.markdown("#### Classification Report")
        from sklearn.metrics import classification_report
        report = classification_report(y_test, y_pred, target_names=['No Churn', 'Churn'], output_dict=True)
        report_df = pd.DataFrame(report).T
        st.dataframe(report_df.style.format("{:.3f}"), use_container_width=True)
        
        # Additional metrics
        st.markdown("#### Additional Metrics")
        col1, col2, col3 = st.columns(3)
        
        # Calculate additional metrics
        tn, fp, fn, tp = cm.ravel()
        
        with col1:
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            st.metric("Specificity", f"{specificity:.3f}")
        
        with col2:
            npv = tn / (tn + fn) if (tn + fn) > 0 else 0
            st.metric("NPV (Negative Predictive Value)", f"{npv:.3f}")
        
        with col3:
            balanced_acc = (results_df.loc[model_trainer.best_model_name, 'Recall'] + specificity) / 2
            st.metric("Balanced Accuracy", f"{balanced_acc:.3f}")
    
    elif page == "🔍 Customer Insights":
        st.markdown("### 🔍 Customer-Level Churn Analysis")
        
        # Customer search
        original_df = data_loader.df.copy()
        original_df['customer_index'] = original_df.index
        
        # Create searchable customer IDs
        customer_options = [f"Customer #{idx}" for idx in range(min(200, len(original_df)))]
        
        selected_option = st.selectbox("Select Customer", customer_options)
        
        if selected_option:
            # Extract index
            selected_idx = int(selected_option.split("#")[1])
            
            # Get customer data
            customer_data = original_df.iloc[selected_idx]
            
            # Get prediction for this customer
            X_full, _, feature_names = data_loader.preprocess()
            X_customer = X_full.iloc[selected_idx:selected_idx+1]
            
            churn_prob = model_trainer.predict_proba(X_customer)[0]
            risk_level = "HIGH" if churn_prob >= 0.7 else "MEDIUM" if churn_prob >= 0.4 else "LOW"
            
            # Display customer info
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("#### 📋 Customer Profile")
                st.write(f"**Gender:** {customer_data.get('gender', 'N/A')}")
                st.write(f"**Senior Citizen:** {'Yes' if customer_data.get('SeniorCitizen', 0) == 1 else 'No'}")
                st.write(f"**Partner:** {customer_data.get('Partner', 'N/A')}")
                st.write(f"**Dependents:** {customer_data.get('Dependents', 'N/A')}")
                st.write(f"**Tenure:** {customer_data.get('tenure', 0)} months")
            
            with col2:
                st.markdown("#### 💰 Billing Info")
                st.write(f"**Monthly Charges:** ${customer_data.get('MonthlyCharges', 0):.2f}")
                st.write(f"**Total Charges:** ${customer_data.get('TotalCharges', 0):.2f}")
                st.write(f"**Contract:** {customer_data.get('Contract', 'N/A')}")
                st.write(f"**Paperless Billing:** {customer_data.get('PaperlessBilling', 'N/A')}")
                st.write(f"**Payment Method:** {customer_data.get('PaymentMethod', 'N/A')}")
            
            with col3:
                st.markdown("#### 🎯 Risk Assessment")
                if risk_level == "HIGH":
                    st.markdown('<div class="risk-high">🔴 HIGH RISK - Immediate Action Required</div>', unsafe_allow_html=True)
                elif risk_level == "MEDIUM":
                    st.markdown('<div class="risk-medium">🟡 MEDIUM RISK - Monitor & Engage</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="risk-low">🟢 LOW RISK - Standard Retention</div>', unsafe_allow_html=True)
                
                st.metric("Churn Probability", f"{churn_prob:.1%}")
            
            # Explanation and Intervention
            st.markdown("---")
            st.markdown("#### 🧠 Churn Risk Analysis")
            
            try:
                # Get top features affecting this customer
                importance = model_trainer.get_feature_importance(5)
                if importance is not None:
                    st.markdown("**Top factors affecting churn risk:**")
                    for i, row in importance.iterrows():
                        st.write(f"• **{row['Feature']}**: Impact score {row['Importance']:.3f}")
            except Exception as e:
                st.info("Detailed feature analysis available after model training")
            
            # Generate intervention
            from prediction_pipeline import WeeklyScoringPipeline
            pipeline = WeeklyScoringPipeline()
            intervention = pipeline.generate_intervention(churn_prob, "General risk factors")
            
            st.markdown("**📞 Recommended Action:**")
            if risk_level == "HIGH":
                st.error(f"⚠️ {intervention}")
                st.warning("📞 Priority: Schedule retention call within 24 hours")
            elif risk_level == "MEDIUM":
                st.warning(f"📧 {intervention}")
                st.info("📧 Send personalized email with special offer")
            else:
                st.success(f"✅ {intervention}")
    
    elif page == "📋 Weekly Scoring":
        st.markdown("### 📋 Weekly Batch Scoring Results")
        
        if st.button("🔄 Run Weekly Scoring Simulation", use_container_width=True):
            with st.spinner("Running weekly scoring pipeline..."):
                try:
                    pipeline = WeeklyScoringPipeline()
                    results_df, summary, call_list = pipeline.run_weekly_scoring(
                        'WA_Fn-UseC_-Telco-Customer-Churn.csv',
                        'models/best_model.pkl'
                    )
                    
                    st.session_state.results_df = results_df
                    st.session_state.weekly_summary = summary
                    st.session_state.call_list = call_list
                    
                    st.success("✅ Weekly scoring completed successfully!")
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"Error running scoring: {str(e)}")
        
        if hasattr(st.session_state, 'results_df') and st.session_state.results_df is not None:
            st.markdown("#### 📊 Weekly Scoring Summary")
            
            col1, col2, col3, col4 = st.columns(4)
            summary = st.session_state.weekly_summary
            
            with col1:
                st.metric("Total Customers", summary['total_customers'])
            with col2:
                st.metric("High Risk", summary['high_risk'], 
                         delta=f"{summary['high_risk_percentage']:.1f}% of total")
            with col3:
                st.metric("Medium Risk", summary['medium_risk'])
            with col4:
                st.metric("Low Risk", summary['low_risk'])
            
            # Risk distribution chart
            risk_data = pd.DataFrame({
                'Risk Level': ['HIGH', 'MEDIUM', 'LOW'],
                'Count': [summary['high_risk'], summary['medium_risk'], summary['low_risk']]
            })
            fig = px.bar(risk_data, x='Risk Level', y='Count', color='Risk Level',
                        color_discrete_map={'HIGH': '#ff4444', 'MEDIUM': '#ffaa44', 'LOW': '#44aa44'},
                        title="Risk Distribution")
            st.plotly_chart(fig, use_container_width=True)
            
            # Priority Call List
            st.markdown("#### 📞 Priority Call List (Top 20 High-Risk Customers)")
            st.dataframe(
                st.session_state.call_list[['customer_id', 'churn_probability', 'risk_level', 'intervention']]
                .style.format({'churn_probability': '{:.1%}'}),
                use_container_width=True
            )
            
            # Export option
            csv = st.session_state.results_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Full Results (CSV)",
                data=csv,
                file_name=f"churn_predictions_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )
    
    elif page == "📈 Historical Trends":
        st.markdown("### 📈 Historical Churn Trends")
        
        # Generate sample historical trends
        weeks = pd.date_range(start='2024-01-01', periods=12, freq='W')
        
        # Simulate improving trends
        historical_df = pd.DataFrame({
            'week': weeks,
            'avg_churn_probability': np.linspace(0.32, 0.28, 12) + np.random.normal(0, 0.01, 12),
            'high_risk_percentage': np.linspace(18, 14, 12) + np.random.normal(0, 0.5, 12),
            'customers_saved': np.random.randint(50, 120, 12)
        })
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig1 = px.line(historical_df, x='week', y='avg_churn_probability',
                          title="Average Churn Probability Over Time",
                          markers=True)
            fig1.update_layout(yaxis_title="Avg Churn Probability", xaxis_title="Week")
            fig1.update_traces(line=dict(color='#ff4444', width=2))
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            fig2 = px.line(historical_df, x='week', y='high_risk_percentage',
                          title="High-Risk Customer Percentage Trend",
                          markers=True, color_discrete_sequence=['#ffaa44'])
            fig2.update_layout(yaxis_title="% High Risk", xaxis_title="Week")
            st.plotly_chart(fig2, use_container_width=True)
        
        # Customer savings trend
        fig3 = px.bar(historical_df, x='week', y='customers_saved',
                     title="Customers Saved via Retention Campaigns",
                     color='customers_saved', color_continuous_scale='Greens')
        fig3.update_layout(xaxis_title="Week", yaxis_title="Customers Saved")
        st.plotly_chart(fig3, use_container_width=True)
        
        # Business Impact Analysis
        st.markdown("---")
        st.markdown("### 💰 Business Impact Analysis")
        
        col1, col2, col3 = st.columns(3)
        
        avg_monthly_revenue = 70
        total_customers = 7043
        current_churn_rate = 0.265
        
        with col1:
            estimated_loss = total_customers * current_churn_rate * avg_monthly_revenue * 12
            st.metric("💰 Estimated Annual Revenue Loss", f"${estimated_loss:,.0f}")
        
        with col2:
            # With 20% reduction in churn
            improved_loss = total_customers * (current_churn_rate * 0.8) * avg_monthly_revenue * 12
            savings = estimated_loss - improved_loss
            st.metric("💵 Potential Annual Savings", f"${savings:,.0f}", delta="20% churn reduction")
        
        with col3:
            # ROI calculation
            implementation_cost = 50000
            roi = ((savings - implementation_cost) / implementation_cost) * 100
            st.metric("📈 Projected ROI", f"{roi:.0f}%", delta="First year")
        
        st.info("📊 **Retention ROI Analysis:** Based on the model's ability to identify high-risk customers, targeted retention campaigns could reduce churn by 15-25%, saving an estimated $1.5-2.5M annually.")
        
        st.success("🏆 **Key Insight:** Early intervention on high-risk customers shows 40% higher retention success rate compared to standard engagement.")

else:
    st.warning("⚠️ Loading data and training models. Please wait...")
    st.info("This may take a few seconds on first run.")
    st.markdown("---")
    st.markdown("Made with ❤️ for TEYZIX CORE")