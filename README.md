# Traffic-AI Sample Project

This workspace contains a simple Traffic AI sample implementation to accompany the report file in the repository.

## Files

- `main.py`: entry point for running the sample model
- `traffic_model.py`: data loading, model training, evaluation, synthetic dataset generation, and prediction utilities
- `data/traffic_data.csv`: example traffic dataset
- `requirements.txt`: Python dependencies
- `.gitignore`: ignore artifacts and temporary files

## How to run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the sample model:
   ```bash
   python main.py
   ```
3. Train and evaluate directly from `traffic_model.py`:
   ```bash
   python traffic_model.py
   ```
4. Generate a synthetic dataset before training:
   ```bash
   python traffic_model.py --generate-data --samples 500
   ```

## Dataset description

The CSV contains traffic records with the following columns:

- `hour`: hour of the day (0-23)
- `day_of_week`: weekday number (0 = Sunday, 6 = Saturday)
- `weather_index`: traffic-impacting weather score (0 = clear, 3 = heavy)
- `is_holiday`: 0 or 1 indicator for holidays
- `vehicle_count`: observed vehicle count in the selected time slot

## Purpose

This sample code demonstrates how to use a basic regression model for traffic flow prediction, making it easier to extend the project with more advanced AI or sensor-based data in the future.

## Notes

- `traffic_model.py` now includes data validation, feature scaling, and model serialization.
- Generated datasets help you test more realistic traffic scenarios and extend the model with additional features later.
