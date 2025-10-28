# Installation Guide

This guide will help you set up the 99acres House Rent Prediction System on your local machine.

## System Requirements

### Minimum Requirements
- **Operating System**: Windows 10/11, macOS 10.14+, or Linux (Ubuntu 18.04+)
- **Python**: 3.7 or higher
- **RAM**: 4GB minimum, 8GB recommended
- **Storage**: 2GB free space
- **Browser**: Chrome browser (for web scraping functionality)

### Recommended Requirements
- **Python**: 3.8 or 3.9
- **RAM**: 8GB or more
- **Storage**: 5GB free space
- **CPU**: Multi-core processor

## Step-by-Step Installation

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/99acres-house-rent-prediction.git
cd 99acres-house-rent-prediction
```

### 2. Set Up Python Environment

#### Option A: Using venv (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

#### Option B: Using conda

```bash
# Create conda environment
conda create -n house-rent-prediction python=3.8
conda activate house-rent-prediction
```

### 3. Install Dependencies

Create a `requirements.txt` file with the following dependencies:

```txt
flask==2.0.1
numpy==1.21.0
pandas==1.3.0
scikit-learn==1.0.0
catboost==1.0.0
matplotlib==3.4.2
seaborn==0.11.1
selenium==4.0.0
webdriver-manager==3.8.0
openpyxl==3.0.7
xlsxwriter==3.0.1
pickle-mixin==1.0.2
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

### 4. Install ChromeDriver

#### Option A: Using webdriver-manager (Recommended)
The project uses `webdriver-manager` which automatically handles ChromeDriver installation.

#### Option B: Manual Installation

1. **Download ChromeDriver**
   - Visit [ChromeDriver Downloads](https://chromedriver.chromium.org/downloads)
   - Download the version matching your Chrome browser
   - Extract the executable file

2. **Add to PATH**
   - **Windows**: Add the ChromeDriver directory to your system PATH
   - **macOS/Linux**: Move to `/usr/local/bin` or add to PATH

3. **Verify Installation**
   ```bash
   chromedriver --version
   ```

### 5. Download the Trained Model

The project requires a pre-trained CatBoost model. If not included in the repository:

1. Run the model training notebook: `99acress Catboost.ipynb`
2. Save the trained model as `cat_tune_model.pkl` in the `Deployment_Flask/` directory

### 6. Verify Installation

Test the installation by running the Flask application:

```bash
cd Deployment_Flask
python app.py
```

You should see output similar to:
```
* Running on http://127.0.0.1:5000
* Debug mode: on
```

Open your browser and navigate to `http://localhost:5000` to verify the application is running.

## Troubleshooting

### Common Issues

#### 1. ChromeDriver Issues

**Error**: `WebDriverException: 'chromedriver' executable needs to be in PATH`

**Solution**:
```bash
# Install webdriver-manager
pip install webdriver-manager

# Or manually add ChromeDriver to PATH
```

#### 2. Model File Missing

**Error**: `FileNotFoundError: [Errno 2] No such file or directory: 'cat_tune_model.pkl'`

**Solution**:
1. Train the model using the provided notebook
2. Ensure the model file is in the correct directory
3. Check file permissions

#### 3. Port Already in Use

**Error**: `OSError: [Errno 98] Address already in use`

**Solution**:
```bash
# Kill the process using port 5000
# On Linux/macOS:
lsof -ti:5000 | xargs kill -9

# On Windows:
netstat -ano | findstr :5000
taskkill /PID <PID> /F
```

#### 4. Python Version Issues

**Error**: `ModuleNotFoundError: No module named 'catboost'`

**Solution**:
```bash
# Ensure you're using Python 3.7+
python --version

# Reinstall with correct Python version
pip install --upgrade pip
pip install catboost
```

### Platform-Specific Instructions

#### Windows

1. **Install Python**
   - Download from [python.org](https://www.python.org/downloads/)
   - Check "Add Python to PATH" during installation

2. **Install Git**
   - Download from [git-scm.com](https://git-scm.com/download/win)

3. **Chrome Browser**
   - Download from [google.com/chrome](https://www.google.com/chrome/)

#### macOS

1. **Install Homebrew** (if not already installed)
   ```bash
   /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
   ```

2. **Install Python and Git**
   ```bash
   brew install python git
   ```

3. **Install Chrome**
   ```bash
   brew install --cask google-chrome
   ```

#### Linux (Ubuntu/Debian)

1. **Update package list**
   ```bash
   sudo apt update
   ```

2. **Install Python and dependencies**
   ```bash
   sudo apt install python3 python3-pip python3-venv git
   ```

3. **Install Chrome**
   ```bash
   wget -q -O - https://dl.google.com/linux/linux_signing_key.pub | sudo apt-key add -
   echo "deb [arch=amd64] http://dl.google.com/linux/chrome/deb/ stable main" | sudo tee /etc/apt/sources.list.d/google-chrome.list
   sudo apt update
   sudo apt install google-chrome-stable
   ```

## Development Setup

### For Data Scientists

1. **Install Jupyter Notebook**
   ```bash
   pip install jupyter notebook
   ```

2. **Install additional ML libraries**
   ```bash
   pip install xgboost lightgbm plotly
   ```

3. **Run notebooks**
   ```bash
   jupyter notebook
   ```

### For Web Developers

1. **Install Flask development tools**
   ```bash
   pip install flask-debugtoolbar flask-cors
   ```

2. **Set up environment variables**
   ```bash
   export FLASK_ENV=development
   export FLASK_DEBUG=1
   ```

## Docker Installation (Optional)

If you prefer using Docker:

1. **Create Dockerfile**
   ```dockerfile
   FROM python:3.8-slim
   
   WORKDIR /app
   COPY requirements.txt .
   RUN pip install -r requirements.txt
   
   COPY . .
   EXPOSE 5000
   
   CMD ["python", "Deployment_Flask/app.py"]
   ```

2. **Build and run**
   ```bash
   docker build -t house-rent-prediction .
   docker run -p 5000:5000 house-rent-prediction
   ```

## Next Steps

After successful installation:

1. Read the [Usage Guide](USAGE.md) to learn how to use the application
2. Check the [Technical Documentation](TECHNICAL.md) for implementation details
3. Review the [API Documentation](API.md) for integration information

## Support

If you encounter issues not covered in this guide:

1. Check the [Issues](https://github.com/yourusername/99acres-house-rent-prediction/issues) page
2. Create a new issue with detailed error information
3. Include your system information and error logs