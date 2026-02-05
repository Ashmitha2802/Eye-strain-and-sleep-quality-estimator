import pandas as pd
import random

df = pd.read_csv("../data/sleep_data.csv")

new_rows = []

for _, row in df.iterrows():
    for _ in range(2):  # each row → 2 new samples
        blink = max(10, int(row["blink_rate"] + random.randint(-3, 3)))
        yawn = max(0, int(row["yawn_count"] + random.randint(-1, 1)))
        eye_close = round(max(1.5, row["eye_close_time"] + random.uniform(-0.5, 0.5)), 2)

        # Re-label logically
        if blink < 20 and yawn < 2:
            label = "Good"
        elif yawn >= 4 or eye_close > 5:
            label = "Poor"
        else:
            label = "Moderate"

        new_rows.append([blink, yawn, eye_close, label])

new_df = pd.DataFrame(new_rows, columns=df.columns)

final_df = pd.concat([df, new_df], ignore_index=True)
final_df.to_csv("../data/sleep_data_augmented.csv", index=False)

print("Augmented dataset size:", len(final_df))

