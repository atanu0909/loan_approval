"""
Comprehensive Loan Approval Prediction System
=============================================

This system provides:
1. Data preprocessing and exploration
2. Feature engineering
3. Multiple ML models training and evaluation
4. Model comparison and selection
5. Prediction interface
6. Model deployment utilities
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
import warnings
warnings.filterwarnings('ignore')

class LoanApprovalPredictor:
    """
    A comprehensive loan approval prediction system with multiple ML models
    """
    
    def __init__(self, data_path):
        """Initialize the predictor with data path"""
        self.data_path = data_path
        self.data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_importance = None
        
    def load_data(self):
        """Load and display basic information about the dataset"""
        print("Loading dataset...")
        self.data = pd.read_csv(self.data_path)
        
        # Clean column names (remove extra spaces)
        self.data.columns = [col.strip() for col in self.data.columns]
        
        print(f"Dataset loaded successfully!")
        print(f"Shape: {self.data.shape}")
        print(f"Columns: {list(self.data.columns)}")
        
        return self.data
    
    def explore_data(self):
        """Comprehensive data exploration"""
        if self.data is None:
            self.load_data()
            
        print("\n" + "="*60)
        print("DATA EXPLORATION")
        print("="*60)
        
        # Basic info
        print("\n1. Basic Information:")
        print(self.data.info())
        
        print("\n2. Statistical Summary:")
        print(self.data.describe())
        
        print("\n3. Missing Values:")
        missing_values = self.data.isnull().sum()
        print(missing_values[missing_values > 0])
        
        print("\n4. Target Variable Distribution:")
        target_counts = self.data['loan_status'].value_counts()
        print(target_counts)
        print(f"Approval Rate: {target_counts['Approved'] / len(self.data) * 100:.2f}%")
        
        print("\n5. Categorical Variables:")
        categorical_cols = ['education', 'self_employed', 'loan_status']
        for col in categorical_cols:
            if col in self.data.columns:
                print(f"\n{col}:")
                print(self.data[col].value_counts())
        
        # Visualizations
        self.create_visualizations()
        
    def create_visualizations(self):
        """Create comprehensive visualizations"""
        print("\n6. Creating Visualizations...")
        
        # Set up the plotting style
        plt.style.use('default')
        
        # 1. Target distribution
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Loan status distribution
        self.data['loan_status'].value_counts().plot(kind='bar', ax=axes[0,0], color=['skyblue', 'lightcoral'])
        axes[0,0].set_title('Loan Status Distribution')
        axes[0,0].set_xlabel('Loan Status')
        axes[0,0].set_ylabel('Count')
        axes[0,0].tick_params(axis='x', rotation=45)
        
        # Income vs Loan Amount scatter
        approved = self.data[self.data['loan_status'] == 'Approved']
        rejected = self.data[self.data['loan_status'] == 'Rejected']
        
        axes[0,1].scatter(approved['income_annum']/1000000, approved['loan_amount']/1000000, 
                         alpha=0.6, color='green', label='Approved')
        axes[0,1].scatter(rejected['income_annum']/1000000, rejected['loan_amount']/1000000, 
                         alpha=0.6, color='red', label='Rejected')
        axes[0,1].set_xlabel('Annual Income (Millions)')
        axes[0,1].set_ylabel('Loan Amount (Millions)')
        axes[0,1].set_title('Income vs Loan Amount by Status')
        axes[0,1].legend()
        
        # CIBIL Score distribution
        self.data.boxplot(column='cibil_score', by='loan_status', ax=axes[1,0])
        axes[1,0].set_title('CIBIL Score Distribution by Loan Status')
        axes[1,0].set_xlabel('Loan Status')
        axes[1,0].set_ylabel('CIBIL Score')
        
        # Loan term distribution
        loan_term_status = pd.crosstab(self.data['loan_term'], self.data['loan_status'])
        loan_term_status.plot(kind='bar', ax=axes[1,1], color=['lightcoral', 'skyblue'])
        axes[1,1].set_title('Loan Term vs Status')
        axes[1,1].set_xlabel('Loan Term (years)')
        axes[1,1].set_ylabel('Count')
        axes[1,1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('loan_analysis_basic.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 2. Correlation heatmap
        plt.figure(figsize=(12, 10))
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        correlation_matrix = self.data[numeric_cols].corr()
        
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                   square=True, linewidths=0.5)
        plt.title('Feature Correlation Matrix')
        plt.tight_layout()
        plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("Visualizations saved as 'loan_analysis_basic.png' and 'correlation_matrix.png'")
    
    def preprocess_data(self):
        """Comprehensive data preprocessing"""
        if self.data is None:
            self.load_data()
            
        print("\n" + "="*60)
        print("DATA PREPROCESSING")
        print("="*60)
        
        # Create a copy for preprocessing
        processed_data = self.data.copy()
        
        # 1. Handle missing values (if any)
        print("1. Handling missing values...")
        missing_before = processed_data.isnull().sum().sum()
        processed_data = processed_data.dropna()  # Simple approach - can be improved
        missing_after = processed_data.isnull().sum().sum()
        print(f"Missing values before: {missing_before}, after: {missing_after}")
        
        # 2. Feature Engineering
        print("2. Creating new features...")
        
        # Total assets
        processed_data['total_assets'] = (processed_data['residential_assets_value'] + 
                                        processed_data['commercial_assets_value'] + 
                                        processed_data['luxury_assets_value'] + 
                                        processed_data['bank_asset_value'])
        
        # Loan to income ratio
        processed_data['loan_to_income_ratio'] = processed_data['loan_amount'] / processed_data['income_annum']
        
        # Asset to loan ratio
        processed_data['asset_to_loan_ratio'] = processed_data['total_assets'] / processed_data['loan_amount']
        
        # Income per dependent
        processed_data['income_per_dependent'] = processed_data['income_annum'] / (processed_data['no_of_dependents'] + 1)
        
        # CIBIL score categories
        processed_data['cibil_category'] = pd.cut(processed_data['cibil_score'], 
                                                 bins=[0, 600, 700, 800, 1000],
                                                 labels=['Poor', 'Fair', 'Good', 'Excellent'])
        
        # 3. Encode categorical variables
        print("3. Encoding categorical variables...")
        
        # Binary encoding for education and self_employed
        processed_data['education_encoded'] = processed_data['education'].map({'Graduate': 1, 'Not Graduate': 0})
        processed_data['self_employed_encoded'] = processed_data['self_employed'].map({'Yes': 1, 'No': 0})
        
        # Target encoding
        processed_data['loan_status_encoded'] = processed_data['loan_status'].map({'Approved': 1, 'Rejected': 0})
        
        # One-hot encoding for CIBIL category
        cibil_dummies = pd.get_dummies(processed_data['cibil_category'], prefix='cibil')
        processed_data = pd.concat([processed_data, cibil_dummies], axis=1)
        
        # 4. Select features for modeling
        feature_columns = [
            'no_of_dependents', 'income_annum', 'loan_amount', 'loan_term', 'cibil_score',
            'residential_assets_value', 'commercial_assets_value', 'luxury_assets_value', 
            'bank_asset_value', 'education_encoded', 'self_employed_encoded',
            'total_assets', 'loan_to_income_ratio', 'asset_to_loan_ratio', 'income_per_dependent'
        ]
        
        # Add CIBIL category dummies
        cibil_dummy_cols = [col for col in processed_data.columns if col.startswith('cibil_')]
        feature_columns.extend(cibil_dummy_cols)
        
        X = processed_data[feature_columns]
        y = processed_data['loan_status_encoded']
        
        print(f"Features selected: {len(feature_columns)}")
        print(f"Final dataset shape: {X.shape}")
        
        # 5. Train-test split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # 6. Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"Training set: {self.X_train.shape}")
        print(f"Test set: {self.X_test.shape}")
        
        return X, y
    
    def train_models(self):
        """Train multiple ML models"""
        if self.X_train is None:
            self.preprocess_data()
            
        print("\n" + "="*60)
        print("MODEL TRAINING")
        print("="*60)
        
        # Define models
        models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(random_state=42),
            'SVM': SVC(random_state=42, probability=True),
            'Naive Bayes': GaussianNB()
        }
        
        results = {}
        
        print("Training models...")
        for name, model in models.items():
            print(f"\nTraining {name}...")
            
            # For models that work better with scaled data
            if name in ['Logistic Regression', 'SVM']:
                X_train_use = self.X_train_scaled
                X_test_use = self.X_test_scaled
            else:
                X_train_use = self.X_train
                X_test_use = self.X_test
            
            # Train model
            model.fit(X_train_use, self.y_train)
            
            # Make predictions
            y_pred = model.predict(X_test_use)
            y_pred_proba = model.predict_proba(X_test_use)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            cv_scores = cross_val_score(model, X_train_use, self.y_train, cv=5)
            
            if y_pred_proba is not None:
                auc_score = roc_auc_score(self.y_test, y_pred_proba)
            else:
                auc_score = None
            
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'auc': auc_score,
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            print(f"Accuracy: {accuracy:.4f}")
            print(f"CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
            if auc_score:
                print(f"AUC Score: {auc_score:.4f}")
        
        self.models = results
        return results
    
    def evaluate_models(self):
        """Comprehensive model evaluation"""
        if not self.models:
            self.train_models()
            
        print("\n" + "="*60)
        print("MODEL EVALUATION")
        print("="*60)
        
        # 1. Performance comparison
        performance_df = pd.DataFrame({
            'Model': list(self.models.keys()),
            'Accuracy': [self.models[name]['accuracy'] for name in self.models.keys()],
            'CV_Mean': [self.models[name]['cv_mean'] for name in self.models.keys()],
            'CV_Std': [self.models[name]['cv_std'] for name in self.models.keys()],
            'AUC': [self.models[name]['auc'] for name in self.models.keys()]
        })
        
        print("\nModel Performance Summary:")
        print(performance_df.round(4))
        
        # 2. Best model selection
        best_model_name = performance_df.loc[performance_df['Accuracy'].idxmax(), 'Model']
        best_model = self.models[best_model_name]['model']
        
        print(f"\nBest Model: {best_model_name}")
        print(f"Best Accuracy: {performance_df['Accuracy'].max():.4f}")
        
        # 3. Detailed evaluation for best model
        print(f"\nDetailed Classification Report for {best_model_name}:")
        best_predictions = self.models[best_model_name]['predictions']
        print(classification_report(self.y_test, best_predictions, 
                                  target_names=['Rejected', 'Approved']))
        
        # 4. Confusion Matrix
        cm = confusion_matrix(self.y_test, best_predictions)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Rejected', 'Approved'],
                   yticklabels=['Rejected', 'Approved'])
        plt.title(f'Confusion Matrix - {best_model_name}')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 5. ROC Curves
        plt.figure(figsize=(10, 8))
        for name, results in self.models.items():
            if results['probabilities'] is not None:
                fpr, tpr, _ = roc_curve(self.y_test, results['probabilities'])
                plt.plot(fpr, tpr, label=f"{name} (AUC = {results['auc']:.3f})")
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves Comparison')
        plt.legend()
        plt.grid(True)
        plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 6. Feature Importance (for tree-based models)
        if hasattr(best_model, 'feature_importances_'):
            feature_names = self.X_train.columns
            importances = best_model.feature_importances_
            
            feature_importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            print(f"\nTop 10 Important Features ({best_model_name}):")
            print(feature_importance_df.head(10))
            
            # Plot feature importance
            plt.figure(figsize=(10, 8))
            top_features = feature_importance_df.head(15)
            plt.barh(range(len(top_features)), top_features['importance'])
            plt.yticks(range(len(top_features)), top_features['feature'])
            plt.xlabel('Feature Importance')
            plt.title(f'Top 15 Feature Importances - {best_model_name}')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            self.feature_importance = feature_importance_df
        
        return performance_df, best_model_name, best_model
    
    def hyperparameter_tuning(self, model_name='Random Forest'):
        """Perform hyperparameter tuning for specified model"""
        if not self.models:
            self.train_models()
            
        print(f"\n" + "="*60)
        print(f"HYPERPARAMETER TUNING - {model_name}")
        print("="*60)
        
        if model_name == 'Random Forest':
            model = RandomForestClassifier(random_state=42)
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
            X_use = self.X_train
            
        elif model_name == 'Gradient Boosting':
            model = GradientBoostingClassifier(random_state=42)
            param_grid = {
                'n_estimators': [100, 200],
                'learning_rate': [0.05, 0.1, 0.2],
                'max_depth': [3, 5, 7]
            }
            X_use = self.X_train
            
        elif model_name == 'Logistic Regression':
            model = LogisticRegression(random_state=42, max_iter=1000)
            param_grid = {
                'C': [0.1, 1, 10, 100],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            }
            X_use = self.X_train_scaled
            
        else:
            print(f"Hyperparameter tuning not implemented for {model_name}")
            return None
        
        print(f"Performing Grid Search CV for {model_name}...")
        grid_search = GridSearchCV(
            model, param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X_use, self.y_train)
        
        print(f"\nBest parameters: {grid_search.best_params_}")
        print(f"Best CV score: {grid_search.best_score_:.4f}")
        
        # Evaluate on test set
        if model_name in ['Logistic Regression']:
            X_test_use = self.X_test_scaled
        else:
            X_test_use = self.X_test
            
        test_score = grid_search.score(X_test_use, self.y_test)
        print(f"Test accuracy: {test_score:.4f}")
        
        return grid_search.best_estimator_, grid_search.best_params_
    
    def predict_single_loan(self, loan_data):
        """Predict loan approval for a single application"""
        if not self.models:
            self.train_models()
        
        # Get the best model
        performance_df, best_model_name, best_model = self.evaluate_models()
        
        # Prepare the input data
        # This should match the feature engineering done in preprocessing
        loan_df = pd.DataFrame([loan_data])
        
        # Feature engineering (same as in preprocessing)
        loan_df['total_assets'] = (loan_df['residential_assets_value'] + 
                                 loan_df['commercial_assets_value'] + 
                                 loan_df['luxury_assets_value'] + 
                                 loan_df['bank_asset_value'])
        
        loan_df['loan_to_income_ratio'] = loan_df['loan_amount'] / loan_df['income_annum']
        loan_df['asset_to_loan_ratio'] = loan_df['total_assets'] / loan_df['loan_amount']
        loan_df['income_per_dependent'] = loan_df['income_annum'] / (loan_df['no_of_dependents'] + 1)
        
        # Encoding
        loan_df['education_encoded'] = loan_df['education'].map({'Graduate': 1, 'Not Graduate': 0})
        loan_df['self_employed_encoded'] = loan_df['self_employed'].map({'Yes': 1, 'No': 0})
        
        # CIBIL categories
        loan_df['cibil_category'] = pd.cut(loan_df['cibil_score'], 
                                         bins=[0, 600, 700, 800, 1000],
                                         labels=['Poor', 'Fair', 'Good', 'Excellent'])
        
        cibil_dummies = pd.get_dummies(loan_df['cibil_category'], prefix='cibil')
        loan_df = pd.concat([loan_df, cibil_dummies], axis=1)
        
        # Select features (same as training)
        feature_columns = [col for col in self.X_train.columns if col in loan_df.columns]
        
        # Handle missing CIBIL dummy columns
        for col in self.X_train.columns:
            if col not in loan_df.columns:
                loan_df[col] = 0
        
        X_single = loan_df[self.X_train.columns]
        
        # Scale if needed
        if best_model_name in ['Logistic Regression', 'SVM']:
            X_single_scaled = self.scaler.transform(X_single)
            prediction = best_model.predict(X_single_scaled)[0]
            probability = best_model.predict_proba(X_single_scaled)[0]
        else:
            prediction = best_model.predict(X_single)[0]
            probability = best_model.predict_proba(X_single)[0]
        
        result = {
            'prediction': 'Approved' if prediction == 1 else 'Rejected',
            'probability_approved': probability[1],
            'probability_rejected': probability[0],
            'model_used': best_model_name
        }
        
        return result
    
    def generate_report(self):
        """Generate comprehensive analysis report"""
        print("\n" + "="*60)
        print("COMPREHENSIVE LOAN APPROVAL ANALYSIS REPORT")
        print("="*60)
        
        if self.data is None:
            self.load_data()
            
        if not self.models:
            self.train_models()
            
        performance_df, best_model_name, best_model = self.evaluate_models()
        
        print(f"\nDATASET SUMMARY:")
        print(f"- Total Records: {len(self.data)}")
        print(f"- Approved Loans: {(self.data['loan_status'] == 'Approved').sum()}")
        print(f"- Rejected Loans: {(self.data['loan_status'] == 'Rejected').sum()}")
        print(f"- Approval Rate: {(self.data['loan_status'] == 'Approved').mean() * 100:.2f}%")
        
        print(f"\nKEY INSIGHTS:")
        print(f"- Average Income (Approved): ${self.data[self.data['loan_status'] == 'Approved']['income_annum'].mean():,.0f}")
        print(f"- Average Income (Rejected): ${self.data[self.data['loan_status'] == 'Rejected']['income_annum'].mean():,.0f}")
        print(f"- Average CIBIL (Approved): {self.data[self.data['loan_status'] == 'Approved']['cibil_score'].mean():.0f}")
        print(f"- Average CIBIL (Rejected): {self.data[self.data['loan_status'] == 'Rejected']['cibil_score'].mean():.0f}")
        
        print(f"\nMODEL PERFORMANCE:")
        print(f"- Best Model: {best_model_name}")
        print(f"- Best Accuracy: {performance_df['Accuracy'].max():.4f}")
        print(f"- Cross-validation Score: {performance_df.loc[performance_df['Model'] == best_model_name, 'CV_Mean'].values[0]:.4f}")
        
        if self.feature_importance is not None:
            print(f"\nTOP 5 IMPORTANT FEATURES:")
            for i, row in self.feature_importance.head(5).iterrows():
                print(f"- {row['feature']}: {row['importance']:.4f}")
        
        print(f"\nRECOMMENDations:")
        print("- Focus on CIBIL score improvement programs")
        print("- Consider income-to-loan ratio in preliminary screening")
        print("- Implement asset verification for high-value loans")
        print("- Regular model retraining with new data")


def main():
    """Main function to run the complete analysis"""
    # Initialize the predictor
    predictor = LoanApprovalPredictor('loan_approval_dataset.csv')
    
    # Run complete analysis
    print("Starting Comprehensive Loan Approval Analysis...")
    
    # 1. Load and explore data
    predictor.explore_data()
    
    # 2. Preprocess data
    predictor.preprocess_data()
    
    # 3. Train and evaluate models
    predictor.evaluate_models()
    
    # 4. Hyperparameter tuning for best models
    print("\nPerforming hyperparameter tuning...")
    tuned_rf, best_params_rf = predictor.hyperparameter_tuning('Random Forest')
    tuned_gb, best_params_gb = predictor.hyperparameter_tuning('Gradient Boosting')
    
    # 5. Generate final report
    predictor.generate_report()
    
    # 6. Example prediction
    print("\n" + "="*60)
    print("EXAMPLE PREDICTION")
    print("="*60)
    
    sample_loan = {
        'no_of_dependents': 2,
        'education': 'Graduate',
        'self_employed': 'No',
        'income_annum': 5000000,
        'loan_amount': 15000000,
        'loan_term': 10,
        'cibil_score': 750,
        'residential_assets_value': 8000000,
        'commercial_assets_value': 2000000,
        'luxury_assets_value': 5000000,
        'bank_asset_value': 3000000
    }
    
    result = predictor.predict_single_loan(sample_loan)
    print(f"Sample Loan Application:")
    for key, value in sample_loan.items():
        print(f"  {key}: {value}")
    
    print(f"\nPrediction Result:")
    print(f"  Status: {result['prediction']}")
    print(f"  Probability of Approval: {result['probability_approved']:.3f}")
    print(f"  Model Used: {result['model_used']}")
    
    return predictor


if __name__ == "__main__":
    predictor = main()
