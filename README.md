Air Quality Index (AQI) Forecasting Using Machine Learning

Predicts tomorrow's AQI for an Indian city from today's air quality, using a Random Forest model trained on CPCB city-wise daily data (2015-2020). Includes a Streamlit app that gives the forecast, the AQI category and health recommendations.



Problem Statement

Air pollution affects public health, and authorities and citizens need advance warning of bad air days. This project builds a model that forecasts the next day's AQI so that health advisories can be issued in time.

Why forecast tomorrow instead of today?

AQI is calculated directly from pollutant levels (PM2.5, PM10, NO2, SO2, CO, O3) with a fixed CPCB formula. Predicting today's AQI from today's pollutants is therefore a formula lookup: almost any model scores R2 close to 0.99 and proves nothing. Forecasting tomorrow's AQI is a real prediction problem, so that is the task here.

Dataset
Source: Air Quality Data in India (2015-2020) on Kaggle (city_day.csv), based on Central Pollution Control Board (CPCB) data.
Raw data: 29,531 daily records, 26 cities, 2015-01-01 to 2020-07-01.
After cleaning: 14,043 daily records for 8 cities (Bengaluru, Chennai, Delhi, Gurugram, Hyderabad, Lucknow, Patna, Visakhapatnam).
Approach

1. Cleaning (eda.py)

Kept cities with at least 1,400 days of data and less than 30% missing AQI. Many cities had only a few months of history.
Removed impossible values: AQI above 500 (the scale ends at 500; the raw data reaches 2049), negative readings, and CO above 50 (sensor error). Real pollution spikes were kept.
Rebuilt a full daily calendar for each city, then filled gaps of up to 5 days with time-based interpolation. Longer gaps were not filled, and rows with no AQI were dropped.
PM10 was dropped as a feature because about 44% of it is still missing after cleaning.

2. Exploratory analysis (reports/)

Delhi's average AQI is 381 in November and 356 in January, against 131 in August.
North Indian cities (Delhi, Patna, Lucknow, Gurugram) peak in winter, while Chennai and Bengaluru stay between about 70 and 130 all year. So city and month are useful features.
PM10 (0.89) and PM2.5 (0.86) correlate most strongly with AQI.

3. Features (train_model.py)

Today's AQI, yesterday's AQI, the AQI two days ago, and their 3-day average
Today's PM2.5, NO2, SO2, CO and O3
Month (sine and cosine, to capture the yearly cycle)
City (one-hot encoded)
Lag features are only built from consecutive days, so a gap in the data never gives a wrong "yesterday".

4. Train/test split A time-based split was used: the last 365 days are the test set. A random split would let the model learn from days after the ones it is tested on.

Results

Test set: the last 365 days (2019-07 to 2020-07), 2,889 records. The model never saw these in training.

Model	MAE	RMSE	R2
Baseline (tomorrow = today)	20.38	32.34	0.876
Linear Regression	21.68	30.93	0.886
Random Forest	17.40	25.69	0.922
The Random Forest is about 15% better than the "tomorrow equals today" baseline on MAE, and on average its forecast is within about 17 AQI points of the real value.
AQI changes slowly from day to day, so even the simple baseline scores well. The comparison against it is the honest measure of what the model adds.
Most important features: PM2.5 (60%) and today's AQI (32%).
Limitations
The test year includes the COVID-19 lockdown (March to July 2020), when pollution fell sharply and unusually. Performance in a normal year may differ.
Only 8 cities are covered, and each is represented by a small number of monitoring stations.
Weather (wind, temperature, humidity, rainfall) is not used. Adding it is the most likely way to improve the forecast.
It forecasts one day ahead only, and large sudden spikes (for example around Diwali or crop burning) are hard to predict.
Future Improvements
Add weather data and compare Gradient Boosting and XGBoost with hyperparameter tuning
Forecast several days ahead
Predict the AQI category (classification) as well as the value
Pull live data from a pollution API instead of manual input
Project Structure
AQI_Prediction/
├── data/
│   ├── city_day.csv             # raw Kaggle data
│   └── air_quality_clean.csv    # created by eda.py
├── models/
│   └── aqi_model.pkl            # created by train_model.py
├── reports/                     # charts created by eda.py
├── app.py                       # Streamlit web app
├── eda.py                       # cleaning + exploratory analysis
├── train_model.py               # feature engineering, training, evaluation
├── recommendations.py           # AQI category + health advice
├── requirement.txt
└── README.md
How to Run
bash
# 1. Create and activate a virtual environment (optional but recommended)
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 2. Install dependencies
pip install -r requirement.txt

# 3. Download city_day.csv from Kaggle and place it in the data/ folder

# 4. Clean the data and create the charts
python eda.py

# 5. Train the model
python train_model.py

# 6. Start the app
streamlit run app.py
Tech Stack

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Streamlit

Author

Siddhant Selkar LinkedIn | GitHub | selkarsiddhant87@gmail.com