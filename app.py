import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# Set page configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# Title and description
st.title("Credit Card Fraud Detection System")
st.markdown("""
This application uses a deep learning model to detect fraudulent credit card transactions.
Upload transaction data or input transaction features manually to get predictions.
""")

# Define the expected column order globally
EXPECTED_COLUMNS = ['Time', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10',
                   'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19', 'V20',
                   'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28', 'Amount']

# Load the trained model and scaler
@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model('model/credit_card_fraud_model.h5')
        with open('model/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        return model, scaler
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None

model, scaler = load_model()

# Sidebar for navigation
page = st.sidebar.selectbox(
    "Choose a page",
    ["Single Prediction", "Batch Prediction", "Model Information"]
)

def preprocess_data(data):
    """Preprocess the input data using the loaded scaler"""
    scaled_data = scaler.transform(data)
    reshaped_data = scaled_data.reshape((scaled_data.shape[0], 1, scaled_data.shape[1]))
    return reshaped_data

def predict_fraud(data):
    """Make predictions using the loaded model"""
    processed_data = preprocess_data(data)
    prediction = model.predict(processed_data)
    return prediction

if page == "Single Prediction":
    st.header("Single Transaction Prediction")
    
    # Create input fields for all features
    st.subheader("Enter Transaction Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        time = st.number_input("Time", min_value=0.0)
        v1 = st.number_input("V1")
        v3 = st.number_input("V3")
        v5 = st.number_input("V5")
        v7 = st.number_input("V7")
        v9 = st.number_input("V9")
        v11 = st.number_input("V11")
        v13 = st.number_input("V13")
        v15 = st.number_input("V15")
        v17 = st.number_input("V17")
        v19 = st.number_input("V19")
        v21 = st.number_input("V21")
        v23 = st.number_input("V23")
        v25 = st.number_input("V25")
        v27 = st.number_input("V27")
        
    with col2:
        amount = st.number_input("Amount", min_value=0.0)
        v2 = st.number_input("V2")
        v4 = st.number_input("V4")
        v6 = st.number_input("V6")
        v8 = st.number_input("V8")
        v10 = st.number_input("V10")
        v12 = st.number_input("V12")
        v14 = st.number_input("V14")
        v16 = st.number_input("V16")
        v18 = st.number_input("V18")
        v20 = st.number_input("V20")
        v22 = st.number_input("V22")
        v24 = st.number_input("V24")
        v26 = st.number_input("V26")
        v28 = st.number_input("V28")

    if st.button("Predict"):
        # Define the expected column order
        expected_columns = ['Time', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10',
                          'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19', 'V20',
                          'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28', 'Amount']
        
        # Create a DataFrame with the input values in the correct order
        input_data = pd.DataFrame([[time, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10,
                                  v11, v12, v13, v14, v15, v16, v17, v18, v19, v20,
                                  v21, v22, v23, v24, v25, v26, v27, v28, amount]], 
                                columns=expected_columns)
        
        prediction = predict_fraud(input_data)
        probability = prediction[0][0]
        
        st.subheader("Prediction Result")
        col1, col2 = st.columns(2)
        
        with col1:
            if probability > 0.5:
                st.error("⚠️ Fraudulent Transaction Detected")
            else:
                st.success("✅ Legitimate Transaction")
        
        with col2:
            st.metric("Fraud Probability", f"{probability:.2%}")

elif page == "Batch Prediction":
    st.header("Batch Transaction Prediction")
    
    uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
    
    if uploaded_file is not None:
        try:
            # Read the uploaded data
            data = pd.read_csv(uploaded_file)
            
            # Remove 'Class' column if present
            if 'Class' in data.columns:
                actual_labels = data['Class']
                data = data.drop('Class', axis=1)
                st.info("'Class' column detected and will be used for comparison with predictions.")
            else:
                actual_labels = None
            
            # Use the global column order
            # Check if all required columns are present
            
            # Check if all required columns are present
            missing_columns = [col for col in EXPECTED_COLUMNS if col not in data.columns]
            if missing_columns:
                st.error(f"Missing required columns: {', '.join(missing_columns)}")
                st.write("Required columns:", expected_columns)
                st.stop()
            
            # Reorder columns to match training data
            data = data[EXPECTED_COLUMNS]
            
            st.write("Preview of processed data:")
            st.write(data.head())
            
            if st.button("Predict Batch"):
                predictions = predict_fraud(data)
                results = pd.DataFrame({
                    'Transaction_ID': range(len(predictions)),
                    'Fraud_Probability': predictions.flatten(),
                    'Prediction': (predictions > 0.5).flatten().astype(int)
                })
                
                # Add actual labels if available
                if actual_labels is not None:
                    results['Actual_Class'] = actual_labels
                    
                st.subheader("Prediction Results")
                st.write(results)
                
                # Download results
                csv = results.to_csv(index=False)
                st.download_button(
                    label="Download Predictions",
                    data=csv,
                    file_name="fraud_predictions.csv",
                    mime="text/csv"
                )
                
                # Visualize results
                if actual_labels is not None:
                    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 5))
                else:
                    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
                
                # Distribution of fraud probabilities
                sns.histplot(data=results, x='Fraud_Probability', bins=50, ax=ax1)
                ax1.set_title('Distribution of Fraud Probabilities')
                
                # Count of predictions
                sns.countplot(data=results, x='Prediction', ax=ax2)
                ax2.set_title('Count of Predictions')
                
                # Compare with actual labels if available
                if actual_labels is not None:
                    from sklearn.metrics import confusion_matrix
                    cm = confusion_matrix(results['Actual_Class'], results['Prediction'])
                    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax3)
                    ax3.set_title('Confusion Matrix')
                    ax3.set_xlabel('Predicted')
                    ax3.set_ylabel('Actual')
                
                plt.tight_layout()
                st.pyplot(fig)
                
                # Show metrics if actual labels are available
                if actual_labels is not None:
                    from sklearn.metrics import classification_report
                    st.subheader("Model Performance Metrics")
                    report = classification_report(results['Actual_Class'], results['Prediction'])
                    st.text(report)
                
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")
            st.write("Please ensure your CSV file contains the following columns:")
            st.write(expected_columns)

else:  # Model Information page
    st.header("Model Information")
    
    st.subheader("Model Architecture")
    st.code("""
    RNN Model with 6 Hidden Layers:
    1. Input LSTM Layer (128 units) with ReLU
    2. LSTM Layer (64 units) with ReLU
    3. LSTM Layer (32 units) with tanh
    4. LSTM Layer (16 units) with sigmoid
    5. LSTM Layer (8 units) with PReLU
    6. LSTM Layer (4 units) with ELU
    Output Layer: Dense (1 unit) with sigmoid activation
    """)
    
    st.subheader("Model Performance")
    st.write("""
    The model was trained on historical credit card transaction data with the following features:
    - Time: Number of seconds elapsed between this transaction and the first transaction
    - Amount: Transaction amount
    - V1-V28: Principal components obtained with PCA
    """)
    
    st.subheader("How to Use")
    st.write("""
    1. **Single Prediction**: Enter the transaction details manually to get an instant prediction
    2. **Batch Prediction**: Upload a CSV file with multiple transactions to get predictions in bulk
    3. **Results Interpretation**:
        - Probability > 0.5: Transaction is likely fraudulent
        - Probability ≤ 0.5: Transaction is likely legitimate
    """)
