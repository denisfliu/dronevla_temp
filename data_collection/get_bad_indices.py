import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # or 'Agg' if you don't need GUI windows
import matplotlib.pyplot as plt
import cv2
import json


# --- SETTINGS ---
IMAGE_KEY = "3pov_1"  # Change to 'wrist_image', '3pov_1', etc. as needed
STATE_OUTPUT_DIR = "marked_bad_indices"
os.makedirs(STATE_OUTPUT_DIR, exist_ok=True)

# --- Ask for base data directory ---
base_data_dir = "/home/javier/.cache/huggingface/lerobot/jatucker/dronevla_7_2_2025_goomba_33/data/chunk-000"

# --- Utility: decode image column ---
def decode_image_column(images_column):
    frames = []
    for entry in images_column:
        img_bytes = entry['bytes']
        np_arr = np.frombuffer(img_bytes, np.uint8)
        img_rgb = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        frame = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    return frames

# --- Viewer loop for each parquet file ---
parquet_files = sorted(f for f in os.listdir(base_data_dir) if f.endswith(".parquet"))

for parquet_file in parquet_files:
    file_path = os.path.join(base_data_dir, parquet_file)
    print(f"\nLoading: {file_path}")
    df = pd.read_parquet(file_path)

    if IMAGE_KEY not in df.columns:
        print(f"Column '{IMAGE_KEY}' not found in {parquet_file}, skipping.")
        continue

    frames = decode_image_column(df[IMAGE_KEY])
    states = np.stack(df["state"].values)
    index = 0
    marked_bad = set()

    fig, ax = plt.subplots()
    im_display = ax.imshow(frames[index])
    title = ax.set_title(f"{parquet_file} | Frame {index} | State: {states[index]}")
    plt.axis("off")

    def update_display():
        im_display.set_data(frames[index])
        title.set_text(f"{parquet_file} | Frame {index} | State: {states[index]}")
        fig.canvas.draw_idle()

    def on_key(event):
        global index
        if event.key == 'right':
            index = min(index + 1, len(frames) - 1)
            update_display()
        elif event.key == 'left':
            index = max(index - 1, 0)
            update_display()
        elif event.key == 'b':
            print(f"Marked bad: Frame {index}")
            marked_bad.add(index)
        elif event.key == 'u':
            print(f"Unmarked: Frame {index}")
            marked_bad.discard(index)
        elif event.key == 'q':
            out_file = os.path.join(STATE_OUTPUT_DIR, parquet_file.replace(".parquet", "_bad_indices.json"))
            with open(out_file, "w") as f:
                json.dump(sorted(marked_bad), f, indent=2)
            print(f"Saved marked indices to: {out_file}")
            plt.close()

    fig.canvas.mpl_connect('key_press_event', on_key)
    plt.show()
