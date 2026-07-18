"""Generate mock building energy data for AI optimization experiments."""

from energy_optimizer.config import DATA_DIR, DATA_FILE, DAYS_TO_SIMULATE, RANDOM_SEED
from energy_optimizer.data_generation import create_energy_dataset


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    energy_df = create_energy_dataset(days=DAYS_TO_SIMULATE, seed=RANDOM_SEED)
    energy_df.to_csv(DATA_FILE, index=False)

    print("Data generation completed.")
    print(f"Saved: {DATA_FILE}")
    print(f"Rows: {len(energy_df)} (Expected: {DAYS_TO_SIMULATE * 24})")
    print("Preview:")
    print(energy_df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
