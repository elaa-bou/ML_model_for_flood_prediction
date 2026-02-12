# 🌊 Flood Prediction ML Platform

A comprehensive Streamlit web application for training and deploying machine learning models to predict flood probability.

## Features

### 📊 Data Upload & EDA
- Upload training and test datasets
- View data statistics and distributions
- Analyze missing values
- Visualize feature correlations
- Interactive correlation heatmap

### 🔧 Feature Engineering
- Automatic feature selection based on correlation
- Create interaction features
- Generate polynomial features
- Statistical feature creation
- Data standardization

### 🤖 Model Training
- Multiple model types:
  - Neural Network (MLP)
  - Deep Neural Network (Keras)
  - Ensemble models
- Customizable hyperparameters
- Real-time training progress
- Performance metrics (RMSE, MAE, R²)
- Visualization of results

### 📈 Predictions
- Generate predictions on test data
- Download submission file
- Single instance prediction
- Risk level interpretation
- Prediction distribution analysis

## Installation

1. Install required packages:
```bash
pip install -r requirements.txt
```

2. Run the Streamlit app:
```bash
streamlit run flood_prediction_app.py
```

## Usage

### Step 1: Upload Data
1. Navigate to "📊 Data Upload & EDA"
2. Upload your train.csv and test.csv files
3. Explore the data through various tabs

### Step 2: Feature Engineering
1. Go to "🔧 Feature Engineering"
2. Select correlation threshold for feature selection
3. Choose feature engineering options
4. Apply settings

### Step 3: Train Model
1. Navigate to "🤖 Model Training"
2. Select your model type and configure parameters
3. Click "🚀 Train Model"
4. View performance metrics and visualizations

### Step 4: Generate Predictions
1. Go to "📈 Predictions"
2. Click "🎯 Generate Predictions"
3. Download the submission file
4. Optionally test single instance predictions

## Model Types

### Neural Network (MLP)
- Scikit-learn's MLPRegressor
- Customizable hidden layers
- Early stopping support

### Deep Neural Network
- TensorFlow/Keras implementation
- 4-layer architecture with batch normalization
- Dropout regularization
- Configurable epochs and batch size

### Ensemble Models
- Multiple models with different random seeds
- Weighted averaging based on validation performance
- Improved prediction stability

## File Structure

```
.
├── flood_prediction_app.py  # Main Streamlit application
├── requirements.txt          # Python dependencies
├── README.md                # This file
├── train.csv                # Training data (upload via UI)
└── test.csv                 # Test data (upload via UI)
```

## Key Features

- **Interactive UI**: Clean, modern interface with intuitive navigation
- **Real-time Training**: Progress bars and status updates during model training
- **Comprehensive Metrics**: Multiple evaluation metrics for model assessment
- **Visualization**: Charts and plots for data exploration and results
- **Download Results**: Export predictions as CSV for submission
- **Error Handling**: Robust error handling with informative messages

## Tips for Best Results

1. **Feature Selection**: Use correlation threshold around 0.1-0.2 for optimal feature subset
2. **Model Choice**: Ensemble models generally provide the best performance
3. **Hyperparameters**: Start with default values and adjust based on validation metrics
4. **Data Quality**: Ensure your data is properly formatted and handle missing values
5. **Validation**: Pay attention to the gap between train and validation metrics to detect overfitting

## Performance Metrics

- **RMSE (Root Mean Squared Error)**: Lower is better
- **MAE (Mean Absolute Error)**: Lower is better
- **R² Score**: Higher is better (max 1.0)
- **CV RMSE**: Cross-validation RMSE for robustness check

## Troubleshooting

- **Import Errors**: Make sure all dependencies are installed via requirements.txt
- **Memory Issues**: Try reducing batch size or using fewer ensemble models
- **Slow Training**: Reduce epochs or use a smaller network architecture
- **NaN Predictions**: Check for missing values in your data

## License

This project is open-source and available for educational and commercial use.

## Support

For issues or questions, please refer to the Streamlit documentation or create an issue in the repository.
