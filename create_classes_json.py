import pandas as pd
import json

# Path to your labels.csv
csv_file = "labels.csv"  # change if needed
json_file = "classes.json"

# Read CSV
df = pd.read_csv(csv_file)

# Create dictionary: Class ID (as string) -> Class Name
class_dict = {}
for idx, row in df.iterrows():
    class_dict[str(idx)] = row["Name"]

# Save as JSON
with open(json_file, "w") as f:
    json.dump(class_dict, f, indent=4)

print(f"Saved {json_file} successfully!")
