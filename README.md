# AI-Based Energy Consumption Optimization

This project predicts a building's hourly energy consumption from outdoor temperature and occupancy, then triggers optimization directives when forecasted demand exceeds a peak threshold.

## Tech Stack

- Python
- pandas
- matplotlib
- scikit-learn
- uv (package and environment manager)

## Run

```powershell
uv run generate_data.py
uv run energy_ai_optimizer.py
```

## Generated Artifacts

- `data/energy_log.csv`
- `reports/energy_optimization_report.png`

