import pdfplumber
import pandas as pd
from pathlib import Path

def extract_drivers_components_table(pdf_path):
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"No such file: {pdf_path}")

    drivers_table = None

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            tables = page.extract_tables()
            for table in tables:
                # Ignore small tables
                if table and len(table) > 5 and len(table[0]) > 3:
                    # Check if the table contains the expected header or keywords
                    header = [col.strip().lower() for col in table[0]]
                    if "Driver" in header and "Gearbox case" in header:
                        drivers_table = table
                        break
            if drivers_table:
                break

    if not drivers_table:
        raise ValueError("No valid drivers components table found in PDF.")

    # Assume first row = header
    header = drivers_table[0]
    rows = drivers_table[1:]

    # Clean up header and rows
    df = pd.DataFrame(rows, columns=[c.strip().replace('\n', ' ') for c in header])

    return df


# Quick usage example
if __name__ == "__main__":
    pdf_path = "/Users/nooralindeflaten/f1_ML_predictor/data/external/FiA_documents_2023/2023 Abu Dhabi Grand Prix - PU elements used per driver up to now.pdf"
    try:
        df = extract_drivers_components_table(pdf_path)
        print(df.head())  # Display the first few rows of the DataFrame
    except Exception as e:
        print(f"Error: {e}")