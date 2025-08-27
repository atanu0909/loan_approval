"""
Loan Approval Prediction Interface
==================================

Simple interface for making loan approval predictions
"""

import pandas as pd
import numpy as np
import pickle
from loan_approval_system import LoanApprovalPredictor

class LoanPredictionInterface:
    """
    Simple interface for loan approval predictions
    """
    
    def __init__(self, model_path=None):
        if model_path:
            self.load_model(model_path)
        else:
            # Train a new model
            self.predictor = LoanApprovalPredictor('loan_approval_dataset.csv')
            self.predictor.preprocess_data()
            self.predictor.train_models()
            _, self.best_model_name, self.best_model = self.predictor.evaluate_models()
    
    def save_model(self, path='best_loan_model.pkl'):
        """Save the trained model"""
        model_data = {
            'predictor': self.predictor,
            'best_model_name': self.best_model_name,
            'best_model': self.best_model
        }
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"Model saved to {path}")
    
    def load_model(self, path):
        """Load a trained model"""
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
        self.predictor = model_data['predictor']
        self.best_model_name = model_data['best_model_name']
        self.best_model = model_data['best_model']
        print(f"Model loaded from {path}")
    
    def predict_loan_approval(self, 
                            no_of_dependents,
                            education,  # 'Graduate' or 'Not Graduate'
                            self_employed,  # 'Yes' or 'No'
                            income_annum,
                            loan_amount,
                            loan_term,
                            cibil_score,
                            residential_assets_value,
                            commercial_assets_value,
                            luxury_assets_value,
                            bank_asset_value):
        """
        Predict loan approval for given parameters
        
        Parameters:
        -----------
        no_of_dependents : int
            Number of dependents
        education : str
            'Graduate' or 'Not Graduate'
        self_employed : str
            'Yes' or 'No'
        income_annum : float
            Annual income
        loan_amount : float
            Requested loan amount
        loan_term : int
            Loan term in years
        cibil_score : int
            CIBIL credit score
        residential_assets_value : float
            Value of residential assets
        commercial_assets_value : float
            Value of commercial assets
        luxury_assets_value : float
            Value of luxury assets
        bank_asset_value : float
            Bank asset value
        
        Returns:
        --------
        dict : Prediction result with probability and recommendations
        """
        
        loan_data = {
            'no_of_dependents': no_of_dependents,
            'education': education,
            'self_employed': self_employed,
            'income_annum': income_annum,
            'loan_amount': loan_amount,
            'loan_term': loan_term,
            'cibil_score': cibil_score,
            'residential_assets_value': residential_assets_value,
            'commercial_assets_value': commercial_assets_value,
            'luxury_assets_value': luxury_assets_value,
            'bank_asset_value': bank_asset_value
        }
        
        # Get prediction
        result = self.predictor.predict_single_loan(loan_data)
        
        # Add detailed analysis
        total_assets = (residential_assets_value + commercial_assets_value + 
                       luxury_assets_value + bank_asset_value)
        loan_to_income_ratio = loan_amount / income_annum
        asset_to_loan_ratio = total_assets / loan_amount
        
        # Generate recommendations
        recommendations = []
        
        if result['prediction'] == 'Rejected':
            if cibil_score < 700:
                recommendations.append("Improve CIBIL score to above 700")
            if loan_to_income_ratio > 5:
                recommendations.append("Consider reducing loan amount or increasing income")
            if asset_to_loan_ratio < 1:
                recommendations.append("Increase asset base relative to loan amount")
        
        if result['prediction'] == 'Approved' and result['probability_approved'] < 0.7:
            recommendations.append("While approved, consider strengthening financial profile")
        
        # Enhanced result
        enhanced_result = {
            'prediction': result['prediction'],
            'confidence': result['probability_approved'],
            'model_used': result['model_used'],
            'analysis': {
                'total_assets': total_assets,
                'loan_to_income_ratio': loan_to_income_ratio,
                'asset_to_loan_ratio': asset_to_loan_ratio,
                'cibil_category': 'Excellent' if cibil_score >= 800 else 
                               'Good' if cibil_score >= 700 else
                               'Fair' if cibil_score >= 600 else 'Poor'
            },
            'recommendations': recommendations
        }
        
        return enhanced_result
    
    def batch_predict(self, csv_file_path, output_path='predictions.csv'):
        """
        Make predictions for a batch of applications from CSV file
        
        Parameters:
        -----------
        csv_file_path : str
            Path to CSV file with loan applications
        output_path : str
            Path to save predictions
        """
        
        # Load data
        batch_data = pd.read_csv(csv_file_path)
        
        # Make predictions
        predictions = []
        for _, row in batch_data.iterrows():
            try:
                result = self.predict_loan_approval(
                    no_of_dependents=row['no_of_dependents'],
                    education=row['education'],
                    self_employed=row['self_employed'],
                    income_annum=row['income_annum'],
                    loan_amount=row['loan_amount'],
                    loan_term=row['loan_term'],
                    cibil_score=row['cibil_score'],
                    residential_assets_value=row['residential_assets_value'],
                    commercial_assets_value=row['commercial_assets_value'],
                    luxury_assets_value=row['luxury_assets_value'],
                    bank_asset_value=row['bank_asset_value']
                )
                predictions.append({
                    'loan_id': row.get('loan_id', ''),
                    'prediction': result['prediction'],
                    'confidence': result['confidence'],
                    'loan_to_income_ratio': result['analysis']['loan_to_income_ratio'],
                    'cibil_category': result['analysis']['cibil_category']
                })
            except Exception as e:
                predictions.append({
                    'loan_id': row.get('loan_id', ''),
                    'prediction': 'Error',
                    'confidence': 0,
                    'error': str(e)
                })
        
        # Save results
        results_df = pd.DataFrame(predictions)
        results_df.to_csv(output_path, index=False)
        print(f"Batch predictions saved to {output_path}")
        
        return results_df


# Example usage and testing
def test_interface():
    """Test the prediction interface"""
    print("Testing Loan Prediction Interface...")
    
    # Initialize interface
    interface = LoanPredictionInterface()
    
    # Test single prediction
    print("\n1. Testing Single Prediction:")
    result = interface.predict_loan_approval(
        no_of_dependents=2,
        education='Graduate',
        self_employed='No',
        income_annum=6000000,
        loan_amount=18000000,
        loan_term=15,
        cibil_score=780,
        residential_assets_value=10000000,
        commercial_assets_value=5000000,
        luxury_assets_value=8000000,
        bank_asset_value=4000000
    )
    
    print(f"Prediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']:.3f}")
    print(f"CIBIL Category: {result['analysis']['cibil_category']}")
    print(f"Loan-to-Income Ratio: {result['analysis']['loan_to_income_ratio']:.2f}")
    print(f"Recommendations: {result['recommendations']}")
    
    # Save model for future use
    interface.save_model()
    
    return interface


if __name__ == "__main__":
    interface = test_interface()
