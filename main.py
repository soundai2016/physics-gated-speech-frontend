import plot_static
import analysis_pipeline
from config import RESULTS_DIR, export_static_system_tables
import json
import pandas as pd

def merge_tables_to_json():
    """Reads all CSVs in TABLES_DIR and dumps them into a single JSON."""
    tables_dir = RESULTS_DIR / 'tables'
    all_tables = {}
    
    for csv_file in sorted(tables_dir.glob("*.csv")):
        df = pd.read_csv(csv_file)
        all_tables[csv_file.stem] = df.to_dict(orient="records")
    
    json_path = RESULTS_DIR / "all_tables.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(all_tables, f, indent=4, ensure_ascii=False)
    print(f"[OK] All tables merged and saved to: {json_path}")

def main():
    print("\n" + "="*70)
    print(" EmoVoice Data-Driven Pipeline (IEEE Access Formatted)")
    print("="*70 + "\n")

    print("[1/5] Exporting Static System Configuration (Tables 1-4)...")
    export_static_system_tables()

    print("[2/5] Generating Architecture & Spectrogram (Figure 1)...")
    plot_static.plot_architecture()

    print("[3/5] Computing Dynamic Enhancement Metrics (Figure 2 & Table 6)...")
    plot_static.data_driven_enhancement_metrics()

    print("[4/5] Executing Data-Driven CSV Analysis (Tables 5 & 7)...")
    print("[5/5] Generating Dynamic Statistical Visualizations (Figures 3, 4)...")
    analysis_pipeline.run_data_pipeline()
    
    print("[6/6] Merging all Tables into a single JSON file...")
    merge_tables_to_json()

    print("\n" + "="*70)
    print(f"[OK] Pipeline Completed Successfully!")
    print(f"  -> All numbered Tables merged into: {(RESULTS_DIR / 'all_tables.json').absolute()}")
    print(f"  -> All numbered Figures (1, 2, 3, 4) saved to: {RESULTS_DIR.absolute()}")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()