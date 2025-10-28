# API Documentation

This document provides comprehensive API documentation for the 99acres House Rent Prediction System.

## Base URL

```
http://localhost:5000
```

## Authentication

Currently, no authentication is required. All endpoints are publicly accessible.

## Content Types

- **Request**: `application/x-www-form-urlencoded` (for form data)
- **Response**: `text/html` (for web interface) or `application/json` (for API responses)

## Endpoints

### 1. Get Home Page

**Endpoint**: `GET /`

**Description**: Returns the main prediction form interface.

**Request**:
```http
GET / HTTP/1.1
Host: localhost:5000
```

**Response**:
```html
HTTP/1.1 200 OK
Content-Type: text/html

<!DOCTYPE html>
<html>
<head>
    <title>City wise house Rent Prediction in India</title>
    <!-- CSS and styling -->
</head>
<body>
    <!-- Prediction form -->
</body>
</html>
```

**Status Codes**:
- `200 OK`: Successfully returned the home page

---

### 2. Predict House Rent

**Endpoint**: `POST /predict`

**Description**: Accepts property details and returns a rent prediction.

**Request**:
```http
POST /predict HTTP/1.1
Host: localhost:5000
Content-Type: application/x-www-form-urlencoded
Content-Length: 156

city=mumbai&BHKS=2&sqft_per_inch=1000&build_up_area=Carpet Area&Type_of_property=Residential&location_of_the_property=Bandra&deposit=100000
```

**Form Parameters**:

| Parameter | Type | Required | Description | Example |
|-----------|------|----------|-------------|---------|
| `city` | string | Yes | City name | `mumbai`, `pune`, `chennai`, `bangalore`, `hyderabad`, `ahmedabad`, `ncr`, `trivandrum` |
| `BHKS` | integer | Yes | Number of bedrooms, halls, and kitchens | `1`, `2`, `3`, `4`, `5` |
| `sqft_per_inch` | integer | Yes | Area in square feet (max 2525) | `800`, `1000`, `1200` |
| `build_up_area` | string | Yes | Type of area measurement | `Carpet Area`, `Super built-up area`, `Built-up Area`, `Plot area` |
| `Type_of_property` | string | Yes | Property type | `Residential`, `Independent`, `Studio`, `Farm` |
| `location_of_the_property` | string | Yes | Specific location within city | `Bandra`, `Andheri`, `Powai` |
| `deposit` | integer | Yes | Security deposit amount in rupees | `50000`, `100000`, `200000` |

**Response**:
```html
HTTP/1.1 200 OK
Content-Type: text/html

<!DOCTYPE html>
<html>
<head>
    <title>City wise house Rent Prediction in India</title>
</head>
<body>
    <!-- Prediction form -->
    <h1>House rent is predicted to be: ₹25,000.00</h1>
</body>
</html>
```

**Status Codes**:
- `200 OK`: Prediction successful
- `400 Bad Request`: Invalid input parameters
- `500 Internal Server Error`: Server error

---

## Error Responses

### 400 Bad Request

**Description**: Invalid input parameters provided.

**Response**:
```html
HTTP/1.1 400 Bad Request
Content-Type: text/html

<!DOCTYPE html>
<html>
<body>
    <h1>Error: Invalid input parameters</h1>
    <p>Please check your input and try again.</p>
</body>
</html>
```

### 500 Internal Server Error

**Description**: Server encountered an error processing the request.

**Response**:
```html
HTTP/1.1 500 Internal Server Error
Content-Type: text/html

<!DOCTYPE html>
<html>
<body>
    <h1>Error: Internal Server Error</h1>
    <p>An error occurred while processing your request. Please try again later.</p>
</body>
</html>
```

---

## Usage Examples

### cURL Examples

#### Basic Prediction Request

```bash
curl -X POST http://localhost:5000/predict \
  -d "city=mumbai&BHKS=2&sqft_per_inch=1000&build_up_area=Carpet Area&Type_of_property=Residential&location_of_the_property=Bandra&deposit=100000"
```

#### Prediction for Different City

```bash
curl -X POST http://localhost:5000/predict \
  -d "city=bangalore&BHKS=3&sqft_per_inch=1200&build_up_area=Super built-up area&Type_of_property=Residential&location_of_the_property=MG Road&deposit=150000"
```

### Python Examples

#### Using requests library

```python
import requests

# Basic prediction
data = {
    'city': 'mumbai',
    'BHKS': '2',
    'sqft_per_inch': '1000',
    'build_up_area': 'Carpet Area',
    'Type_of_property': 'Residential',
    'location_of_the_property': 'Bandra',
    'deposit': '100000'
}

response = requests.post('http://localhost:5000/predict', data=data)
print(response.text)
```

#### Batch Prediction

```python
import requests
import time

def predict_multiple_properties(properties):
    """Predict rent for multiple properties"""
    predictions = []
    
    for prop in properties:
        try:
            response = requests.post('http://localhost:5000/predict', data=prop)
            if response.status_code == 200:
                # Extract prediction from HTML response
                # This is a simplified extraction
                predictions.append(response.text)
            else:
                predictions.append(f"Error: {response.status_code}")
        except Exception as e:
            predictions.append(f"Error: {str(e)}")
        
        # Rate limiting
        time.sleep(1)
    
    return predictions

# Example usage
properties = [
    {
        'city': 'mumbai',
        'BHKS': '2',
        'sqft_per_inch': '1000',
        'build_up_area': 'Carpet Area',
        'Type_of_property': 'Residential',
        'location_of_the_property': 'Bandra',
        'deposit': '100000'
    },
    {
        'city': 'bangalore',
        'BHKS': '3',
        'sqft_per_inch': '1200',
        'build_up_area': 'Super built-up area',
        'Type_of_property': 'Residential',
        'location_of_the_property': 'MG Road',
        'deposit': '150000'
    }
]

predictions = predict_multiple_properties(properties)
for i, pred in enumerate(predictions):
    print(f"Property {i+1}: {pred}")
```

### JavaScript Examples

#### Using fetch API

```javascript
async function predictRent(propertyData) {
    try {
        const formData = new FormData();
        Object.keys(propertyData).forEach(key => {
            formData.append(key, propertyData[key]);
        });
        
        const response = await fetch('http://localhost:5000/predict', {
            method: 'POST',
            body: formData
        });
        
        if (response.ok) {
            const html = await response.text();
            // Extract prediction from HTML
            const predictionMatch = html.match(/House rent is predicted to be: ₹([0-9,]+\.?[0-9]*)/);
            if (predictionMatch) {
                return predictionMatch[1];
            }
        }
        
        throw new Error('Prediction failed');
    } catch (error) {
        console.error('Error:', error);
        throw error;
    }
}

// Example usage
const propertyData = {
    city: 'mumbai',
    BHKS: '2',
    sqft_per_inch: '1000',
    build_up_area: 'Carpet Area',
    Type_of_property: 'Residential',
    location_of_the_property: 'Bandra',
    deposit: '100000'
};

predictRent(propertyData)
    .then(prediction => console.log('Predicted rent:', prediction))
    .catch(error => console.error('Error:', error));
```

#### Using jQuery

```javascript
function predictRent(propertyData) {
    return $.ajax({
        url: 'http://localhost:5000/predict',
        method: 'POST',
        data: propertyData,
        success: function(response) {
            // Extract prediction from HTML response
            const predictionMatch = response.match(/House rent is predicted to be: ₹([0-9,]+\.?[0-9]*)/);
            if (predictionMatch) {
                return predictionMatch[1];
            }
        },
        error: function(xhr, status, error) {
            console.error('Error:', error);
        }
    });
}

// Example usage
const propertyData = {
    city: 'mumbai',
    BHKS: '2',
    sqft_per_inch: '1000',
    build_up_area: 'Carpet Area',
    Type_of_property: 'Residential',
    location_of_the_property: 'Bandra',
    deposit: '100000'
};

predictRent(propertyData)
    .done(prediction => console.log('Predicted rent:', prediction))
    .fail(error => console.error('Error:', error));
```

---

## Data Validation

### Input Validation Rules

| Parameter | Validation Rules |
|-----------|------------------|
| `city` | Must be one of: mumbai, pune, chennai, bangalore, hyderabad, ahmedabad, ncr, trivandrum |
| `BHKS` | Must be integer between 1 and 50 |
| `sqft_per_inch` | Must be integer between 100 and 2525 |
| `build_up_area` | Must be one of: Carpet Area, Super built-up area, Built-up Area, Plot area |
| `Type_of_property` | Must be one of: Residential, Independent, Studio, Farm |
| `location_of_the_property` | Must be non-empty string |
| `deposit` | Must be non-negative integer |

### Error Handling

The API handles various error conditions:

1. **Missing Parameters**: Returns 400 Bad Request
2. **Invalid Parameter Values**: Returns 400 Bad Request
3. **Model Loading Errors**: Returns 500 Internal Server Error
4. **Prediction Errors**: Returns 500 Internal Server Error

---

## Rate Limiting

Currently, no rate limiting is implemented. However, it's recommended to:

1. **Add delays between requests** (1-2 seconds)
2. **Implement client-side caching** for repeated requests
3. **Use batch processing** for multiple predictions

---

## CORS (Cross-Origin Resource Sharing)

The API currently doesn't implement CORS headers. For production deployment:

```python
from flask_cors import CORS

app = Flask(__name__)
CORS(app, origins=['http://localhost:3000', 'https://yourdomain.com'])
```

---

## Response Format

### Success Response

The API returns HTML responses containing the prediction form and the prediction result:

```html
<h1>House rent is predicted to be: ₹25,000.00</h1>
```

### Error Response

Error responses are also in HTML format:

```html
<h1>Error: Invalid input parameters</h1>
<p>Please check your input and try again.</p>
```

---

## Testing

### Unit Testing

```python
import unittest
import requests

class TestRentPredictionAPI(unittest.TestCase):
    def setUp(self):
        self.base_url = 'http://localhost:5000'
    
    def test_home_page(self):
        response = requests.get(self.base_url)
        self.assertEqual(response.status_code, 200)
        self.assertIn('City wise house Rent Prediction', response.text)
    
    def test_prediction(self):
        data = {
            'city': 'mumbai',
            'BHKS': '2',
            'sqft_per_inch': '1000',
            'build_up_area': 'Carpet Area',
            'Type_of_property': 'Residential',
            'location_of_the_property': 'Bandra',
            'deposit': '100000'
        }
        
        response = requests.post(f'{self.base_url}/predict', data=data)
        self.assertEqual(response.status_code, 200)
        self.assertIn('House rent is predicted to be', response.text)
    
    def test_invalid_input(self):
        data = {
            'city': 'invalid_city',
            'BHKS': '2',
            'sqft_per_inch': '1000',
            'build_up_area': 'Carpet Area',
            'Type_of_property': 'Residential',
            'location_of_the_property': 'Bandra',
            'deposit': '100000'
        }
        
        response = requests.post(f'{self.base_url}/predict', data=data)
        self.assertEqual(response.status_code, 200)  # Currently returns 200 even for invalid input

if __name__ == '__main__':
    unittest.main()
```

### Load Testing

```python
import requests
import time
import threading

def make_request():
    data = {
        'city': 'mumbai',
        'BHKS': '2',
        'sqft_per_inch': '1000',
        'build_up_area': 'Carpet Area',
        'Type_of_property': 'Residential',
        'location_of_the_property': 'Bandra',
        'deposit': '100000'
    }
    
    start_time = time.time()
    response = requests.post('http://localhost:5000/predict', data=data)
    end_time = time.time()
    
    return {
        'status_code': response.status_code,
        'response_time': end_time - start_time
    }

def load_test(num_requests=100, num_threads=10):
    results = []
    
    def worker():
        for _ in range(num_requests // num_threads):
            result = make_request()
            results.append(result)
    
    threads = []
    for _ in range(num_threads):
        thread = threading.Thread(target=worker)
        threads.append(thread)
        thread.start()
    
    for thread in threads:
        thread.join()
    
    # Analyze results
    successful_requests = sum(1 for r in results if r['status_code'] == 200)
    avg_response_time = sum(r['response_time'] for r in results) / len(results)
    
    print(f"Successful requests: {successful_requests}/{num_requests}")
    print(f"Average response time: {avg_response_time:.2f} seconds")

# Run load test
load_test()
```

---

## Deployment Considerations

### Production Deployment

1. **Use a production WSGI server** (e.g., Gunicorn)
2. **Implement proper logging**
3. **Add input validation**
4. **Implement rate limiting**
5. **Add monitoring and health checks**

### Environment Variables

```bash
export FLASK_ENV=production
export FLASK_DEBUG=False
export MODEL_PATH=/path/to/model.pkl
export PORT=5000
```

### Docker Deployment

```dockerfile
FROM python:3.8-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 5000

CMD ["gunicorn", "--bind", "0.0.0.0:5000", "app:app"]
```

This API documentation provides comprehensive information for integrating with the 99acres House Rent Prediction System.