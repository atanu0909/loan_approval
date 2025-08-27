# Loan Approval Prediction System

A comprehensive machine learning system for predicting loan approval decisions using multiple algorithms and advanced feature engineering.

## 🚀 Features

- **Comprehensive Data Analysis**: Detailed exploratory data analysis with visualizations
- **Advanced Feature Engineering**: Creates meaningful features from raw data
- **Multiple ML Models**: Implements and compares various algorithms:
  - Logistic Regression
  - Random Forest
  - Gradient Boosting
  - Support Vector Machine
  - Naive Bayes
- **Model Evaluation**: Complete performance analysis with metrics and visualizations
- **Hyperparameter Tuning**: Automated parameter optimization
- **Prediction Interface**: Easy-to-use interface for single and batch predictions
- **Interactive Visualizations**: Beautiful charts and graphs for insights

## 📋 Requirements

```bash
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
seaborn>=0.11.0
plotly>=5.0.0
jupyter>=1.0.0
```

## 🛠️ Installation

1. Clone the repository:
```bash
git clone https://github.com/atanu0909/loan_approval.git
cd loan_approval
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

## 📊 Dataset

The system uses a loan approval dataset with the following features:
- `loan_id`: Unique identifier
- `no_of_dependents`: Number of dependents
- `education`: Education level (Graduate/Not Graduate)
- `self_employed`: Employment status (Yes/No)
- `income_annum`: Annual income
- `loan_amount`: Requested loan amount
- `loan_term`: Loan term in years
- `cibil_score`: Credit score
- `residential_assets_value`: Value of residential assets
- `commercial_assets_value`: Value of commercial assets
- `luxury_assets_value`: Value of luxury assets
- `bank_asset_value`: Bank asset value
- `loan_status`: Target variable (Approved/Rejected)

## 🚀 Usage

### Complete Analysis
Run the complete loan approval analysis:

```python
from loan_approval_system import LoanApprovalPredictor

# Initialize and run complete analysis
predictor = LoanApprovalPredictor('loan_approval_dataset.csv')
predictor.explore_data()
predictor.preprocess_data()
predictor.evaluate_models()
predictor.generate_report()
```

### Quick Prediction Interface
For single predictions:

```python
from prediction_interface import LoanPredictionInterface

# Initialize interface
interface = LoanPredictionInterface()

# Make a prediction
result = interface.predict_loan_approval(
    no_of_dependents=2,
    education='Graduate',
    self_employed='No',
    income_annum=5000000,
    loan_amount=15000000,
    loan_term=10,
    cibil_score=750,
    residential_assets_value=8000000,
    commercial_assets_value=2000000,
    luxury_assets_value=5000000,
    bank_asset_value=3000000
)

print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']:.3f}")
```

### Batch Predictions
For multiple predictions from CSV:

```python
# Batch predict from CSV file
results = interface.batch_predict('new_applications.csv', 'predictions_output.csv')
```

## 📈 Model Performance

The system evaluates multiple models and automatically selects the best performer:

- **Accuracy**: Cross-validated accuracy scores
- **AUC-ROC**: Area under the ROC curve
- **Precision/Recall**: Detailed classification metrics
- **Feature Importance**: Identifies key decision factors

## 🎯 Key Insights

- **CIBIL Score**: Most important factor for loan approval
- **Income-to-Loan Ratio**: Critical for risk assessment
- **Asset Verification**: Important for high-value loans
- **Education Level**: Significant predictor of approval

## 📁 Project Structure

```
loan_approval/
├── loan_approval_dataset.csv      # Dataset
├── loan_approval_system.py        # Main analysis system
├── prediction_interface.py        # Prediction interface
├── requirements.txt               # Dependencies
├── .gitignore                    # Git ignore file
└── README.md                     # This file
```

## 🔧 Advanced Features

### Feature Engineering
- **Total Assets**: Sum of all asset values
- **Loan-to-Income Ratio**: Risk assessment metric
- **Asset-to-Loan Ratio**: Collateral coverage
- **Income per Dependent**: Disposable income calculation
- **CIBIL Categories**: Credit score groupings

### Visualizations
- Correlation heatmaps
- Distribution plots
- ROC curves
- Feature importance charts
- Confusion matrices

### Model Interpretability
- Feature importance rankings
- Model comparison metrics
- Cross-validation results
- Performance visualizations

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**Atanu Ghosh**
- GitHub: [@atanu0909](https://github.com/atanu0909)

## 🙏 Acknowledgments

- Scikit-learn for machine learning algorithms
- Plotly and Matplotlib for visualizations
- Pandas for data manipulation
- The open-source community for inspiration

---

⭐ Star this repository if you find it helpful!
