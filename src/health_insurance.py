import pickle
import pandas as pd
from pathlib import Path

class HealthInsurance:
    
    def __init__(self, model_path='../models/'):
        self.model_path = Path(model_path)
        self._load_artifacts()
    
    def _load_artifacts(self):
        """Load all required parameters and model"""
        try:
            self.age_scaler = pickle.load(open(self.model_path / 'age_scaler.pkl', 'rb'))
            self.annual_premium_scaler = pickle.load(open(self.model_path / 'annual_premium_scaler.pkl', 'rb'))
            self.vintage_scaler = pickle.load(open(self.model_path / 'vintage_scaler.pkl', 'rb'))
            self.target_encode_region_code = pickle.load(open(self.model_path / 'tg_encode_region_code.pkl', 'rb'))
            self.fe_encode_policy = pickle.load(open(self.model_path / 'frq_encode_policy_sales_channel.pkl', 'rb'))
            self.model = pickle.load(open(self.model_path / 'best_model.pkl', 'rb'))
        except FileNotFoundError as e:
            print(f"Error loading files: {e}")
            raise

    def data_cleaning(self, data):
        data = data.copy()
        data.columns = data.columns.str.lower()
        return data
    
    def feature_engineering(self, data):
        data = data.copy()
        
        # Gender encoding
        data['gender'] = data['gender'].apply(lambda x: 0 if x == 'Male' else 1)

        # Vehicle age encoding
        data['vehicle_age'] = data['vehicle_age'].apply(lambda x: 
            0.5 if x == '< 1 Year' else 
            1.5 if x == '1-2 Year' else 
            2.5)

        # Vehicle damage encoding
        data['vehicle_damage'] = data['vehicle_damage'].apply(lambda x: 1 if x == 'Yes' else 0)
        
        return data
    
    def data_preparation(self, data):
        """Final data preparation"""
        data = data.copy()
        
        # Apply scalers
        data['annual_premium'] = self.annual_premium_scaler.transform(data[['annual_premium']].values)
        data['age'] = self.age_scaler.transform(data[['age']].values)
        data['vintage'] = self.vintage_scaler.transform(data[['vintage']].values)
        
        # Apply encoders
        data['region_code'] = data['region_code'].map(self.target_encode_region_code)
        data['policy_sales_channel'] = data['policy_sales_channel'].map(self.fe_encode_policy)
        
        # Fill NA
        data = data.fillna(0)
        
        # Select final columns
        cols_selected = [
            'annual_premium', 'vintage', 'age', 'region_code', 
            'vehicle_damage', 'previously_insured', 'policy_sales_channel'
        ]
        
        return data[cols_selected]

    def predict(self, data):
        """Complete prediction pipeline"""

        # Transformation pipeline
        df_clean = self.data_cleaning(data)
        df_features = self.feature_engineering(df_clean)
        df_prepared = self.data_preparation(df_features)
        
        # Prediction
        predictions = self.model.predict_proba(df_prepared)[:, 1]
        
        # Add scores to the original dataset
        result_data = data.copy()
        result_data['score'] = predictions
        
        return result_data.to_json(orient='records', date_format='iso')

# Class test
if __name__ == "__main__":
    
    # Sample data
    sample_data = pd.DataFrame([{
        'Gender': 'Male',
        'Age': 44,
        'Driving_License': 1,
        'Region_Code': 28.0,
        'Previously_Insured': 0,
        'Vehicle_Age': '> 2 Years',
        'Vehicle_Damage': 'Yes',
        'Annual_Premium': 40454.0,
        'Policy_Sales_Channel': 26.0,
        'Vintage': 217
    }])
    
    try:
        predictor = HealthInsurance()
        result = predictor.predict(sample_data)
        print("Prediction result:")
        print(result)
    except Exception as e:
        print(f"Error: {e}")
