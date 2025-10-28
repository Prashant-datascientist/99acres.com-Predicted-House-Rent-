# Usage Guide

This guide explains how to use the 99acres House Rent Prediction System, from the web application interface to the underlying data science notebooks.

## Web Application Usage

### Accessing the Application

1. **Start the Flask application**
   ```bash
   cd Deployment_Flask
   python app.py
   ```

2. **Open your web browser**
   Navigate to `http://localhost:5000`

3. **You should see the prediction form**

### Making Predictions

The web interface provides a user-friendly form to input property details:

#### Step 1: Select City
Choose from the dropdown menu:
- Mumbai
- Pune
- Chennai
- Bangalore
- Hyderabad
- Ahmedabad
- Delhi (NCR)
- Trivandrum

#### Step 2: Configure BHK
Select the number of bedrooms, halls, and kitchens (1-50):
- **1 BHK**: 1 bedroom, 1 hall, 1 kitchen
- **2 BHK**: 2 bedrooms, 1 hall, 1 kitchen
- **3 BHK**: 3 bedrooms, 1 hall, 1 kitchen
- And so on...

#### Step 3: Enter Area
- **Area in Sq.ft**: Enter the property area (maximum 2525 sq.ft)
- **Area Type**: Choose from:
  - Carpet Area
  - Super Built-up Area
  - Built-up Area
  - Plot Area

#### Step 4: Property Details
- **Property Type**: Select from:
  - Residential
  - Independent
  - Studio
  - Farm
- **Location**: Enter specific location within the city
- **Deposit**: Enter security deposit amount in rupees

#### Step 5: Get Prediction
Click the "Submit" button to get your rent prediction.

### Understanding the Results

The application will display:
- **Predicted Rent**: Monthly rent amount in rupees
- **Confidence**: Based on model performance (R² = 0.87)

## Data Science Notebooks Usage

### Exploratory Data Analysis (EDA)

**File**: `99acres-EDA.ipynb`

This notebook contains comprehensive data analysis:

1. **Data Loading and Inspection**
   ```python
   import pandas as pd
   df = pd.read_csv('data_for_99acres.com.csv')
   df.head()
   ```

2. **Data Quality Assessment**
   - Missing value analysis
   - Outlier detection
   - Data type verification

3. **Statistical Analysis**
   - Descriptive statistics
   - Correlation analysis
   - Distribution plots

4. **Visualization**
   - Price distribution by city
   - Area vs. rent relationships
   - Property type analysis

### Model Training and Evaluation

**File**: `99acress Catboost.ipynb`

This notebook contains the complete machine learning pipeline:

1. **Data Preprocessing**
   ```python
   # Handle missing values
   df.fillna(method='ffill', inplace=True)
   
   # Encode categorical variables
   from sklearn.preprocessing import LabelEncoder
   le = LabelEncoder()
   df['city_encoded'] = le.fit_transform(df['city'])
   ```

2. **Feature Engineering**
   ```python
   # Create new features
   df['price_per_sqft'] = df['rent'] / df['area']
   df['bhk_category'] = pd.cut(df['bhk'], bins=[0,2,3,5,10], labels=['Small','Medium','Large','XLarge'])
   ```

3. **Model Training**
   ```python
   from catboost import CatBoostRegressor
   
   model = CatBoostRegressor(
       iterations=1000,
       learning_rate=0.1,
       depth=6,
       verbose=100
   )
   
   model.fit(X_train, y_train)
   ```

4. **Model Evaluation**
   ```python
   from sklearn.metrics import r2_score, mean_squared_error
   
   predictions = model.predict(X_test)
   r2 = r2_score(y_test, predictions)
   print(f"R² Score: {r2}")
   ```

### Web Scraping

**File**: `webScraping/99acres WebScraping.ipynb`

This notebook handles data collection from 99acres.com:

1. **Setup Selenium**
   ```python
   from selenium import webdriver
   from webdriver_manager.chrome import ChromeDriverManager
   
   driver = webdriver.Chrome(ChromeDriverManager().install())
   ```

2. **Navigate and Extract Data**
   ```python
   # Navigate to property listings
   driver.get("https://www.99acres.com/property-in-jaipur-ffid-page-1")
   
   # Extract property details
   prices = driver.find_elements(By.XPATH, "//td[contains(@id,'srp_tuple_price')]")
   areas = driver.find_elements(By.XPATH, "//td[contains(@id,'srp_tuple_primary_area')]")
   ```

3. **Data Storage**
   ```python
   # Save to CSV
   df.to_csv('scraped_data.csv', index=False)
   ```

## API Usage

### REST API Endpoints

#### GET /
Returns the main prediction form.

**Response**: HTML page with prediction form

#### POST /predict
Accepts property details and returns rent prediction.

**Request Body** (form data):
```
city: string (mumbai, pune, chennai, etc.)
BHKS: integer (1-50)
sqft_per_inch: integer (area in sq.ft)
build_up_area: string (Carpet Area, Super built-up area, etc.)
Type_of_property: string (Residential, Independent, etc.)
location_of_the_property: string
deposit: integer (deposit amount)
```

**Response**:
```json
{
  "prediction_text": "house rant is predicted to be : [predicted_amount]"
}
```

### Example API Usage

#### Using curl
```bash
curl -X POST http://localhost:5000/predict \
  -d "city=mumbai&BHKS=2&sqft_per_inch=1000&build_up_area=Carpet Area&Type_of_property=Residential&location_of_the_property=Bandra&deposit=50000"
```

#### Using Python requests
```python
import requests

data = {
    'city': 'mumbai',
    'BHKS': '2',
    'sqft_per_inch': '1000',
    'build_up_area': 'Carpet Area',
    'Type_of_property': 'Residential',
    'location_of_the_property': 'Bandra',
    'deposit': '50000'
}

response = requests.post('http://localhost:5000/predict', data=data)
print(response.text)
```

## Advanced Usage

### Custom Model Training

1. **Prepare your data**
   ```python
   # Load and preprocess your dataset
   df = pd.read_csv('your_data.csv')
   # Apply the same preprocessing steps as in the notebook
   ```

2. **Train custom model**
   ```python
   from catboost import CatBoostRegressor
   
   # Define your model parameters
   model = CatBoostRegressor(
       iterations=2000,
       learning_rate=0.05,
       depth=8,
       l2_leaf_reg=3,
       verbose=100
   )
   
   # Train the model
   model.fit(X_train, y_train, eval_set=(X_val, y_val))
   ```

3. **Save and deploy**
   ```python
   import pickle
   
   # Save the model
   with open('custom_model.pkl', 'wb') as f:
       pickle.dump(model, f)
   
   # Update the Flask app to use your model
   ```

### Batch Prediction

For predicting multiple properties at once:

```python
import pandas as pd
import requests

# Load your batch data
batch_data = pd.read_csv('batch_properties.csv')

predictions = []
for _, row in batch_data.iterrows():
    data = {
        'city': row['city'],
        'BHKS': str(row['bhk']),
        'sqft_per_inch': str(row['area']),
        'build_up_area': row['area_type'],
        'Type_of_property': row['property_type'],
        'location_of_the_property': row['location'],
        'deposit': str(row['deposit'])
    }
    
    response = requests.post('http://localhost:5000/predict', data=data)
    predictions.append(response.text)

# Save predictions
batch_data['predicted_rent'] = predictions
batch_data.to_csv('predictions.csv', index=False)
```

## Troubleshooting

### Common Issues

#### 1. Prediction Not Working
- **Check input format**: Ensure all fields are filled correctly
- **Verify model file**: Ensure `cat_tune_model.pkl` exists in the Flask directory
- **Check logs**: Look at the Flask console for error messages

#### 2. Web Scraping Issues
- **ChromeDriver**: Ensure ChromeDriver is installed and up-to-date
- **Rate limiting**: Add delays between requests to avoid being blocked
- **Element not found**: Website structure may have changed

#### 3. Performance Issues
- **Memory usage**: Large datasets may require more RAM
- **Model loading**: First prediction may take longer due to model loading

### Getting Help

1. **Check the logs**: Flask application logs provide detailed error information
2. **Verify data format**: Ensure input data matches expected format
3. **Test with sample data**: Use known property details to test the system
4. **Check dependencies**: Ensure all required packages are installed

## Best Practices

### For Web Application
- Always validate input data before sending requests
- Handle errors gracefully in your client application
- Cache predictions for repeated queries
- Monitor application performance

### For Data Science
- Always split data into train/validation/test sets
- Use cross-validation for model evaluation
- Document your preprocessing steps
- Version control your models and data

### For Web Scraping
- Respect robots.txt and terms of service
- Implement proper delays between requests
- Handle errors and retries
- Monitor for website changes

## Examples

### Example 1: Basic Prediction
```python
# Predict rent for a 2BHK apartment in Mumbai
data = {
    'city': 'mumbai',
    'BHKS': '2',
    'sqft_per_inch': '800',
    'build_up_area': 'Carpet Area',
    'Type_of_property': 'Residential',
    'location_of_the_property': 'Andheri',
    'deposit': '100000'
}
```

### Example 2: Commercial Property
```python
# Predict rent for a commercial space
data = {
    'city': 'bangalore',
    'BHKS': '1',
    'sqft_per_inch': '2000',
    'build_up_area': 'Super built-up area',
    'Type_of_property': 'Independent',
    'location_of_the_property': 'MG Road',
    'deposit': '200000'
}
```

This usage guide should help you effectively use the 99acres House Rent Prediction System for both research and practical applications.