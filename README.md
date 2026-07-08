# Project 5: Daily Weather Data Analysis Using Decision Tree Classification

This project demonstrates how to analyze daily weather data and build a Decision Tree Classification model to predict whether it will rain.

## Objective

To classify daily weather conditions into:

- `Rain`
- `No Rain`

using weather features such as temperature, humidity, wind speed, pressure, cloud cover, and rainfall.

## Project Structure

```text
daily-weather-decision-tree/
├── data/
│   └── daily_weather.csv
├── outputs/
├── main.py
├── requirements.txt
└── README.md
```

## Dataset Features

| Column | Description |
| --- | --- |
| `date` | Daily observation date |
| `temperature_c` | Average temperature in Celsius |
| `humidity_percent` | Average humidity percentage |
| `wind_speed_kmph` | Wind speed in km/h |
| `pressure_hpa` | Atmospheric pressure in hPa |
| `cloud_cover_percent` | Cloud cover percentage |
| `rainfall_mm` | Rainfall in millimeters |
| `weather_label` | Target class: `Rain` or `No Rain` |

## Algorithm Used

Decision Tree Classification is a supervised machine learning algorithm that splits data into branches based on feature values. It is easy to understand and useful for classification problems.

## How To Run

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the project:

```bash
python main.py
```

3. Check generated results inside the `outputs/` folder.

## Expected Outputs

After running `main.py`, the following files are generated:

- `outputs/model_metrics.txt`
- `outputs/confusion_matrix.png`
- `outputs/decision_tree.png`

## Conclusion

This project shows how daily weather data can be processed, analyzed, and classified using a Decision Tree model. The model can help identify patterns that influence rainy and non-rainy days.
