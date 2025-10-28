# 99acres.com House Rent Prediction System

A comprehensive machine learning project that predicts house rent prices across major Indian cities using data scraped from 99acres.com. The project includes a complete data science pipeline from web scraping to model deployment with a Flask web application.

## 🏠 Project Overview

This project addresses the challenge of accurately predicting house rent prices in Indian cities by leveraging machine learning techniques. The system scrapes property data from 99acres.com, processes it through extensive data cleaning and feature engineering, and deploys a CatBoost-based prediction model through a user-friendly web interface.

### Key Features

- **Web Scraping**: Automated data collection from 99acres.com using Selenium
- **Data Processing**: Comprehensive EDA and data cleaning pipeline
- **Machine Learning**: Multiple algorithm comparison with CatBoost achieving best performance (R² = 0.87)
- **Web Application**: Flask-based prediction interface
- **Multi-City Support**: Covers major Indian cities including Mumbai, Delhi, Bangalore, Chennai, Pune, Hyderabad, and more

## 📊 Dataset

The dataset contains property information including:
- **Location**: City and specific area within the city
- **Property Details**: BHK configuration, built-up area, property type
- **Financial Information**: Rent price, deposit amount
- **Area Specifications**: Square footage, area type (carpet, built-up, super built-up)

## 🚀 Quick Start

### Prerequisites

- Python 3.7+
- Chrome browser (for web scraping)
- ChromeDriver

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd 99acres-house-rent-prediction
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the web application**
   ```bash
   cd Deployment_Flask
   python app.py
   ```

4. **Access the application**
   Open your browser and navigate to `http://localhost:5000`

## 📁 Project Structure

```
99acres-house-rent-prediction/
├── README.md                           # Project documentation
├── 99acres-EDA.ipynb                  # Exploratory Data Analysis
├── 99acress Catboost.ipynb            # Model training and evaluation
├── 99acres Final work.ipynb           # Complete workflow notebook
├── webScraping/                       # Data collection module
│   ├── 99acres WebScraping.ipynb     # Main scraping notebook
│   ├── WebScraping-Selanium-noerror-code.ipynb  # Error-free scraping code
│   ├── Jaipur_All.csv                # Scraped property data
│   ├── Jaipur_rental_All.csv         # Rental-specific data
│   └── Jaipur1.csv, Jaipur2.csv      # Additional data files
└── Deployment_Flask/                  # Web application
    ├── app.py                         # Flask application
    ├── cat_tune_model.pkl            # Trained CatBoost model
    ├── templates/
    │   └── index.html                # Web interface
    └── static/css/
        └── style.css                 # Styling
```

## 🔧 Technical Implementation

### Data Science Pipeline

1. **Data Collection**
   - Selenium-based web scraping from 99acres.com
   - Handles dynamic content and pagination
   - Robust error handling for web scraping challenges

2. **Data Preprocessing**
   - Missing value imputation
   - Outlier detection and treatment
   - Categorical encoding (Label Encoding + OneHotEncoder)
   - Feature engineering for area calculations

3. **Model Development**
   - Tested 10+ machine learning algorithms
   - CatBoost achieved optimal performance (R² = 0.87)
   - Hyperparameter tuning for model optimization

4. **Model Deployment**
   - Flask web application
   - RESTful API endpoints
   - User-friendly web interface

### Machine Learning Models Tested

- Linear Regression
- Random Forest
- XGBoost
- **CatBoost** (Best Performance)
- Support Vector Regression
- Decision Tree
- And more...

## 🌐 Web Application Usage

### Input Parameters

The web application accepts the following inputs:

1. **City**: Select from major Indian cities
2. **BHK Configuration**: Number of bedrooms, halls, and kitchens (1-50)
3. **Area in Sq.ft**: Property area (maximum 2525 sq.ft)
4. **Area Type**: Carpet Area, Super Built-up Area, Built-up Area, or Plot Area
5. **Property Type**: Residential, Independent, Studio, or Farm
6. **Location**: Specific location within the city
7. **Deposit**: Security deposit amount in rupees

### API Endpoints

- `GET /`: Home page with prediction form
- `POST /predict`: Prediction endpoint that returns rent estimate

## 📈 Model Performance

- **Algorithm**: CatBoost
- **R² Score**: 0.87
- **Cross-validation**: 5-fold CV
- **Feature Importance**: Location and area are primary predictors

## 🛠️ Development Setup

### For Data Scientists

1. **Run EDA Notebook**
   ```bash
   jupyter notebook 99acres-EDA.ipynb
   ```

2. **Train New Models**
   ```bash
   jupyter notebook 99acress\ Catboost.ipynb
   ```

3. **Web Scraping**
   ```bash
   jupyter notebook webScraping/99acres\ WebScraping.ipynb
   ```

### For Web Developers

1. **Flask Development**
   ```bash
   cd Deployment_Flask
   export FLASK_ENV=development
   python app.py
   ```

2. **Model Updates**
   - Replace `cat_tune_model.pkl` with new trained model
   - Ensure feature names match training data

## 🔍 Data Sources

- **Primary Source**: 99acres.com
- **Cities Covered**: Mumbai, Delhi, Bangalore, Chennai, Pune, Hyderabad, Ahmedabad, Trivandrum
- **Data Points**: 30,000+ property listings
- **Update Frequency**: Manual (can be automated)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- 99acres.com for providing the data source
- CatBoost team for the excellent gradient boosting library
- Flask community for the web framework
- Selenium team for web automation tools

## 📞 Contact

For questions or support, please open an issue in the repository.

---

**Note**: This project is for educational and research purposes. Please respect the terms of service of 99acres.com when using the web scraping functionality.