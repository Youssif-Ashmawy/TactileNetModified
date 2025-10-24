import pandas as pd
import os
from pathlib import Path

# analyzer.py
# Path to the directory where model outputs are stored
OUTPUT_DIR = Path("//home/student/khan/youssif/instruct_reward_model/test_results/30_epochs_test") # change the input for analysis 

def load_all_results(output_dir):
    records = []
    for model_dir in output_dir.iterdir():
        csv_path = model_dir / "results.csv"
        if not csv_path.exists():
            print(f"Skipping {model_dir.name}, no results.csv found.")
            continue
        df = pd.read_csv(csv_path)
        df["model"] = model_dir.name
        records.append(df)
    return pd.concat(records, ignore_index=True) if records else pd.DataFrame()

def main():
    df_all = load_all_results(OUTPUT_DIR)

    if df_all.empty:
        print("No results found. Make sure the evaluation outputs exist.")
        return

    # --- Summary Logs ---
    print("=" * 60)
    print("CLIP Score Interpretation")
    print(" - Each score measures how well the generated tactile image aligns with the instruction.")
    print(" - Higher is better (stronger visual-text alignment).")
    print(" - Scores in your setting typically range ~20–35.")
    print(" - This helps compare how well each model follows human feedback.")
    print("=" * 60)

    # --- Mean Score per Model ---
    mean_scores = df_all.groupby("model")["score"].mean().sort_values(ascending=False)
    max_score = df_all["score"].max()
    min_score = df_all["score"].min()

    print("\n=== Mean CLIP Score per Model (Higher is Better) ===")
    print(mean_scores.round(2))
    print(f"\n Score Range Across All Models: min={min_score:.2f}, max={max_score:.2f}")

    # --- Category-wise Mean Scores ---
    print("\n=== Category-wise Mean Scores per Model ===")
    pivot = df_all.pivot_table(index="category", columns="model", values="score", aggfunc="mean")
    print(pivot.round(2))

    # --- Optional Save ---
    pivot.to_csv("/home/student/khan/youssif/instruct_reward_model/analysis_results/30_epochs_test_by_category.csv")  #change the name of the file
    mean_scores.to_csv("/home/student/khan/youssif/instruct_reward_model/analysis_results/30_epochs_test_overall.csv") #change the name of the file

if __name__ == "__main__":
    main()
