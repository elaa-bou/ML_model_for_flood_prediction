"""
app.py - Streamlit Web Interface for Flood Probability Prediction

This file creates an interactive web application for predicting flood probability.
Run with: streamlit run app.py
"""

# Import required libraries
import streamlit as st  # Main Streamlit library for creating the web app
import numpy as np      # For numerical operations
import pandas as pd     # For data manipulation and display
import matplotlib.pyplot as plt  # For creating visualizations
import seaborn as sns   # For enhanced visualizations
import joblib          # For loading the saved model
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow import keras
import warnings
warnings.filterwarnings("ignore")

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
# This MUST be the first Streamlit command
# It sets up the page title, icon, and layout
st.set_page_config(
    page_title="Flood Probability Predictor",  # Shows in browser tab
    page_icon="🌊",                             # Icon in browser tab
    layout="wide",                              # Use full width of the page
    initial_sidebar_state="expanded"            # Sidebar open by default
)

# ============================================================================
# CUSTOM CSS STYLING (optional but makes the app look better)
# ============================================================================
st.markdown("""
    <style>
    /* Style for the main title */
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    /* Style for sub-headers */
    .sub-header {
        font-size: 1.5rem;
        color: #ff7f0e;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    
    /* Style for metric cards */
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    
    /* Style for info boxes */
    .info-box {
        padding: 15px;
        border-radius: 5px;
        background-color: #e3f2fd;
        border-left: 4px solid #1f77b4;
        margin: 10px 0;
        color: #1a1a1a;
    }
    
    /* Style for prediction result box */
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        text-align: center;
        font-size: 2rem;
        font-weight: bold;
        margin: 20px 0;
    }
    
    /* Style for risk levels */
    .risk-low {
        background-color: #d4edda;
        border-left: 4px solid #28a745;
        padding: 10px;
        border-radius: 5px;
    }
    
    .risk-moderate {
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 10px;
        border-radius: 5px;
    }
    
    .risk-high {
        background-color: #f8d7da;
        border-left: 4px solid #dc3545;
        padding: 10px;
        border-radius: 5px;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# LOAD MODEL (with caching for performance)
# ============================================================================
@st.cache_resource  # This decorator caches the model so it's only loaded once
def load_models():
    """
    Load the trained model and model information from disk.
    The @st.cache_resource decorator ensures this only runs once,
    not every time the user interacts with the app.
    
    Returns:
        models: List of trained Keras models
        scaler: StandardScaler for feature normalization
        model_info: Dictionary with model metadata
        error: Error message if loading fails, None otherwise
    """
    try:
        # Load model info - contains feature names, performance metrics, etc.
        model_info = joblib.load('model_info.pkl')
        
        # Load scaler - used to normalize input features
        scaler = joblib.load('scaler.pkl')
        
        # Load all three models - ensemble approach for better accuracy
        models = []
        for i in range(1, 4):
            model = keras.models.load_model(f'flood_model_{i}.keras')
            models.append(model)
        
        return models, scaler, model_info, None
    
    except FileNotFoundError as e:
        # If model files don't exist, return an error message
        error_msg = """
        ⚠️ **Model files not found!**
        
        Please run the training script first:
        ```bash
        python train_model.py
        ```
        
        This will create the necessary model files:
        - flood_model_1.keras
        - flood_model_2.keras
        - flood_model_3.keras
        - scaler.pkl
        - model_info.pkl
        """
        return None, None, None, error_msg

# Load models when the app starts
models, scaler, model_info, load_error = load_models()

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def create_fast_features(df, top_cols):
    """
    Create interaction and polynomial features.
    
    This function engineers new features by:
    1. Creating pairwise interactions (multiplying features together)
    2. Creating squared terms (feature^2)
    3. Computing statistical aggregations (mean, std, max)
    
    Args:
        df: DataFrame with original features
        top_cols: List of top feature names to use
    
    Returns:
        DataFrame with original + engineered features
    """
    df_new = df.copy()

    # Pairwise interactions (top 5 features)
    for i in range(5):
        for j in range(i + 1, 5):
            df_new[f"int_{i}_{j}"] = df[top_cols[i]] * df[top_cols[j]]

    # Squared terms
    for col in top_cols:
        df_new[f"{col}_sq"] = df[col] ** 2

    # Row-wise statistical features
    mat = df[top_cols].values
    df_new["mean"] = mat.mean(axis=1)
    df_new["std"] = mat.std(axis=1)
    df_new["max"] = mat.max(axis=1)

    return df_new

def preprocess_data(df, all_features, train_medians, TOP_COLS):
    """
    Preprocess data for prediction.
    
    Steps:
    1. Extract only the features used during training
    2. Fill missing values with training set medians
    3. Create enhanced features (interactions, polynomials, stats)
    4. Handle any infinite values
    
    Args:
        df: Input DataFrame
        all_features: List of feature names used during training
        train_medians: Dictionary of median values from training set
        TOP_COLS: List of top feature names
    
    Returns:
        Preprocessed DataFrame ready for model prediction
    """
    # Extract features
    df_features = df[all_features].copy()
    
    # Fill missing values
    for col in df_features.columns:
        df_features[col].fillna(train_medians.get(col, 0), inplace=True)
    
    df_features = df_features.replace([np.inf, -np.inf], 0).fillna(0)
    
    # Create enhanced features
    df_enhanced = create_fast_features(df_features, TOP_COLS)
    df_enhanced = df_enhanced.replace([np.inf, -np.inf], 0).fillna(0)
    
    return df_enhanced

def make_predictions(models, scaler, data, val_scores):
    """
    Make predictions using ensemble of models.
    
    The weights are based on validation performance:
    - Best model: 50% weight
    - Second best: 30% weight
    - Third best: 20% weight
    
    Args:
        models: List of trained Keras models
        scaler: Trained StandardScaler
        data: Input data to predict on
        val_scores: Validation RMSE scores for each model
    
    Returns:
        Array of predictions (clipped to [0, 1] range)
    """
    # Scale data
    data_scaled = scaler.transform(data)
    
    # Get predictions from each model
    preds = []
    for model in models:
        p = model.predict(data_scaled, batch_size=1024, verbose=0).flatten()
        preds.append(np.clip(p, 0, 1))
    
    # Weighted ensemble
    order = np.argsort(val_scores)
    final_pred = (
        0.5 * preds[order[0]] +
        0.3 * preds[order[1]] +
        0.2 * preds[order[2]]
    )
    
    return np.clip(final_pred, 0, 1)

# ============================================================================
# HEADER SECTION
# ============================================================================
st.markdown('<h1 class="main-header">🌊 Flood Probability Predictor</h1>', 
            unsafe_allow_html=True)

# Add description
st.markdown("""
<div class="info-box">
This application uses an <b>Ensemble of Deep Neural Networks</b> to predict flood probability 
based on environmental and socio-economic factors. The model analyzes <b>20+ features</b> including 
monsoon intensity, topography, climate change indicators, and infrastructure quality to provide 
accurate flood risk assessments. Simply adjust the sliders below or upload a CSV file for batch predictions!
</div>
""", unsafe_allow_html=True)

# Add a separator
st.markdown("---")

# ============================================================================
# CHECK IF MODELS LOADED
# ============================================================================
# Check if models loaded successfully
if load_error:
    st.error(load_error)
    st.stop()

# ============================================================================
# MAIN LAYOUT - TWO COLUMNS
# ============================================================================
# Create two columns: left for inputs, right for predictions
col1, col2 = st.columns([1, 1])

# ============================================================================
# LEFT COLUMN - INPUT FEATURES
# ============================================================================
with col1:
    st.header("📊 Input Features")
    st.markdown("Adjust the sliders to match your region's characteristics:")
    
    # Get the top 10 most important features for user input
    top_features = model_info['TOP_COLS'][:10]
    
    # Dictionary to store user inputs
    user_inputs = {}
    
    # Create sliders for each top feature
    # We'll create 2 columns of sliders for better layout
    slider_col1, slider_col2 = st.columns(2)
    
    for i, feature in enumerate(top_features):
        # Alternate between columns
        with slider_col1 if i % 2 == 0 else slider_col2:
            # Create a slider for this feature
            # st.slider(label, min_value, max_value, default_value, step)
            user_inputs[feature] = st.slider(
                feature,
                min_value=0.0,
                max_value=100.0,
                value=50.0,
                step=1.0,
                help=f"Adjust the value for {feature}"
            )
    
    # Display current input values in a nice table
    st.subheader("📋 Current Measurements:")
    input_df = pd.DataFrame({
        'Feature': list(user_inputs.keys()),
        'Value': list(user_inputs.values())
    })
    
    # Display the table with custom styling
    st.dataframe(
        input_df.style.highlight_max(axis=0, color='lightgreen'),
        use_container_width=True,
        hide_index=True
    )

# ============================================================================
# RIGHT COLUMN - PREDICTIONS
# ============================================================================
with col2:
    st.header("🎯 Prediction Results")
    
    # Prepare the input data for the model
    # Create a full feature vector with defaults, then update with user inputs
    single_df = pd.DataFrame([{f: 0.0 for f in model_info['all_features']}])
    
    # Update with user input
    for feature, value in user_inputs.items():
        if feature in single_df.columns:
            single_df[feature] = value
    
    # Create a predict button
    # The prediction only happens when this button is clicked
    if st.button('🔮 Predict Flood Probability', type="primary", use_container_width=True):
        
        try:
            # Preprocess the data
            single_processed = preprocess_data(
                single_df,
                model_info['all_features'],
                model_info['train_medians'],
                model_info['TOP_COLS']
            )
            
            # Make prediction
            prediction = make_predictions(
                models,
                scaler,
                single_processed,
                model_info['val_scores']
            )[0]
            
            # Display the prediction in a styled box
            st.markdown(
                f'<div class="prediction-box">Flood Probability: {prediction:.4f} ({prediction*100:.2f}%)</div>',
                unsafe_allow_html=True
            )
            
            # ====================================================================
            # RISK INTERPRETATION
            # ====================================================================
            st.subheader("💡 Risk Assessment")
            
            if prediction < 0.3:
                st.markdown("""
                <div class="risk-low">
                    <h4>🟢 LOW RISK</h4>
                    <p>The flood probability is relatively low. However, continue monitoring weather conditions.</p>
                </div>
                """, unsafe_allow_html=True)
                risk_level = "Low"
                risk_color = "#28a745"
            elif prediction < 0.6:
                st.markdown("""
                <div class="risk-moderate">
                    <h4>🟡 MODERATE RISK</h4>
                    <p>There is a moderate flood probability. Stay alert and prepare emergency plans.</p>
                </div>
                """, unsafe_allow_html=True)
                risk_level = "Moderate"
                risk_color = "#ffc107"
            else:
                st.markdown("""
                <div class="risk-high">
                    <h4>🔴 HIGH RISK</h4>
                    <p>The flood probability is high. Take immediate precautions and follow evacuation orders if issued!</p>
                </div>
                """, unsafe_allow_html=True)
                risk_level = "High"
                risk_color = "#dc3545"
            
            # ====================================================================
            # VISUAL RISK INDICATOR
            # ====================================================================
            st.subheader("📊 Risk Level Indicator")
            
            # Create a progress bar visualization
            fig, ax = plt.subplots(figsize=(10, 2))
            
            # Create colored background for risk zones
            ax.barh([0], [0.3], left=0, height=0.5, color='#28a745', alpha=0.3, label='Low Risk')
            ax.barh([0], [0.3], left=0.3, height=0.5, color='#ffc107', alpha=0.3, label='Moderate Risk')
            ax.barh([0], [0.4], left=0.6, height=0.5, color='#dc3545', alpha=0.3, label='High Risk')
            
            # Plot the actual prediction
            ax.scatter([prediction], [0], s=500, c=risk_color, marker='v', edgecolors='black', linewidths=2, zorder=5)
            ax.text(prediction, 0.35, f'{prediction:.3f}', ha='center', fontweight='bold', fontsize=12)
            
            # Styling
            ax.set_xlim([0, 1])
            ax.set_ylim([-0.5, 0.5])
            ax.set_xlabel('Flood Probability', fontweight='bold', fontsize=12)
            ax.set_yticks([])
            ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3)
            ax.grid(axis='x', alpha=0.3)
            
            st.pyplot(fig)
            
            # ====================================================================
            # INDIVIDUAL MODEL PREDICTIONS
            # ====================================================================
            with st.expander("📊 View Individual Model Predictions"):
                st.markdown("See how each model in the ensemble voted:")
                
                single_scaled = scaler.transform(single_processed)
                
                individual_preds = []
                for i, model in enumerate(models, 1):
                    pred = model.predict(single_scaled, verbose=0)[0][0]
                    individual_preds.append({
                        'Model': f'Model {i}',
                        'Prediction': f'{pred:.4f}',
                        'Percentage': f'{pred*100:.2f}%',
                        'Weight': ['50%', '30%', '20%'][np.argsort(model_info['val_scores']).tolist().index(i-1)]
                    })
                
                individual_df = pd.DataFrame(individual_preds)
                st.dataframe(individual_df, use_container_width=True, hide_index=True)
                
                st.info("💡 The ensemble combines these predictions using weighted averaging based on each model's validation performance.")
            
        except Exception as e:
            st.error(f"❌ Error making prediction: {str(e)}")
            st.exception(e)

# ============================================================================
# SIDEBAR - Additional Information and Features
# ============================================================================
with st.sidebar:
    # About section
    st.header("ℹ️ About This App")
    st.markdown("""
    This application demonstrates how to deploy a machine learning model 
    using **Streamlit** and **TensorFlow**.
    
    **Model Information:**
    - **Algorithm:** Deep Neural Network Ensemble
    - **Number of Models:** 3
    - **Features:** {} original, {} enhanced
    - **Architecture:** 4-layer DNN with dropout
    - **Validation RMSE:** {:.6f}
    - **Validation R²:** {:.4f}
    """.format(
        model_info['n_features_original'],
        model_info['n_features_enhanced'],
        model_info['ensemble_rmse'],
        model_info['ensemble_r2']
    ))
    
    # Feature importance
    st.header("🔝 Top Features")
    st.markdown("Most important features for prediction:")
    
    with st.expander("View Top 15 Features"):
        top_features_df = pd.DataFrame({
            'Rank': range(1, 16),
            'Feature': model_info['TOP_COLS']
        })
        st.dataframe(top_features_df, use_container_width=True, hide_index=True)
    
    # Divider
    st.markdown("---")
    
    # ========================================================================
    # BATCH PREDICTION FEATURE
    # ========================================================================
    st.header("📁 Batch Prediction")
    st.markdown("Upload a CSV file to predict multiple locations at once:")
    
    # File uploader widget
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type="csv",
        help="CSV should contain the same features as the training data"
    )
    
    # Process uploaded file
    if uploaded_file is not None:
        try:
            # Read the CSV file
            batch_data = pd.read_csv(uploaded_file)
            
            st.success(f"✓ File uploaded! Found {len(batch_data)} samples.")
            
            # Show a preview
            with st.expander("📋 View Data Preview"):
                st.dataframe(batch_data.head(10), use_container_width=True)
            
            # Make predictions button
            if st.button('🎯 Generate Batch Predictions', use_container_width=True):
                
                with st.spinner("Generating predictions..."):
                    try:
                        # Preprocess data
                        batch_processed = preprocess_data(
                            batch_data,
                            model_info['all_features'],
                            model_info['train_medians'],
                            model_info['TOP_COLS']
                        )
                        
                        # Make predictions
                        predictions = make_predictions(
                            models,
                            scaler,
                            batch_processed,
                            model_info['val_scores']
                        )
                        
                        # Add predictions to dataframe
                        ID_COL = "id" if "id" in batch_data.columns else batch_data.columns[0]
                        
                        results_df = pd.DataFrame({
                            ID_COL: batch_data[ID_COL] if ID_COL in batch_data.columns else range(len(predictions)),
                            'FloodProbability': predictions
                        })
                        
                        # Add risk classification
                        results_df['RiskLevel'] = results_df['FloodProbability'].apply(
                            lambda x: 'Low' if x < 0.3 else ('Moderate' if x < 0.6 else 'High')
                        )
                        
                        st.success("✅ Predictions generated successfully!")
                        
                        # Display results
                        st.subheader("Results Preview:")
                        st.dataframe(results_df.head(20), use_container_width=True)
                        
                        # Provide download button for results
                        csv = results_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 Download Full Results",
                            data=csv,
                            file_name='flood_predictions.csv',
                            mime='text/csv',
                            use_container_width=True
                        )
                        
                        # Show summary statistics
                        st.subheader("Summary Statistics:")
                        
                        col_a, col_b, col_c = st.columns(3)
                        with col_a:
                            st.metric("Mean Probability", f"{predictions.mean():.4f}")
                        with col_b:
                            st.metric("Max Probability", f"{predictions.max():.4f}")
                        with col_c:
                            st.metric("Min Probability", f"{predictions.min():.4f}")
                        
                        # Risk distribution chart
                        st.subheader("Risk Distribution:")
                        risk_counts = results_df['RiskLevel'].value_counts()
                        
                        fig, ax = plt.subplots(figsize=(8, 5))
                        colors = ['#28a745', '#ffc107', '#dc3545']
                        risk_counts.plot(kind='bar', ax=ax, color=colors, edgecolor='black')
                        ax.set_ylabel('Count', fontweight='bold')
                        ax.set_xlabel('Risk Level', fontweight='bold')
                        ax.set_title('Distribution of Risk Levels', fontweight='bold')
                        ax.grid(axis='y', alpha=0.3)
                        plt.xticks(rotation=0)
                        st.pyplot(fig)
                        
                    except Exception as e:
                        st.error(f"❌ Error processing file: {str(e)}")
                        st.exception(e)
        
        except Exception as e:
            st.error(f"❌ Error reading file: {str(e)}")
    
    # Model Performance
    st.markdown("---")
    st.header("📈 Model Performance")
    
    with st.expander("View Performance Metrics"):
        metrics_df = pd.DataFrame({
            'Metric': ['RMSE', 'MAE', 'R²'],
            'Value': [
                f"{model_info['ensemble_rmse']:.6f}",
                f"{model_info['ensemble_mae']:.6f}",
                f"{model_info['ensemble_r2']:.6f}"
            ]
        })
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)

# ============================================================================
# FOOTER
# ============================================================================
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #7f8c8d; padding: 20px;">
    <p><b>Built with Streamlit 🎈 and TensorFlow 🧠</b></p>
    <p>Flood Probability Prediction using Deep Learning Ensemble</p>
    <p><i>Train your own model with <code>python train_model.py</code></i></p>
</div>
""", unsafe_allow_html=True)