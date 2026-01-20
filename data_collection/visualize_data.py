# import os
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from mpl_toolkits.mplot3d import Axes3D

# # Directory containing parquet files
# data_dir = "/home/javier/.cache/huggingface/lerobot/jatucker/dronevla_3_10_2025_take_off_hat/data/chunk-000"


# # Get list of all parquet files
# data_files = sorted([f for f in os.listdir(data_dir) if f.endswith(".parquet")])

# # Store trajectories and reconstructed trajectories
# trajectories = {}
# reconstructed_trajectories = {}

# def load_parquet_data(file_path):
#     """Loads trajectory data from a parquet file."""
#     return pd.read_parquet(file_path)

# for file in data_files:
#     file_path = os.path.join(data_dir, file)
#     data = load_parquet_data(file_path)
#     import pdb; pdb.set_trace()
#     # Extract trajectory states (x, y, z, yaw)
#     x, y, z, yaw = data['x'].values, data['y'].values, data['z'].values, data['yaw'].values
    
#     # Extract delta actions (dx, dy, dz, dyaw)
#     dx, dy, dz, dyaw = data['dx'].values, data['dy'].values, data['dz'].values, data['dyaw'].values
    
#     # Store the actual trajectory
#     trajectories[file] = (x, y, z, yaw)
    
#     # Reconstruct the trajectory from initial state and deltas
#     x_rec, y_rec, z_rec, yaw_rec = [x[0]], [y[0]], [z[0]], [yaw[0]]
#     for i in range(1, len(dx)):
#         new_yaw = yaw_rec[-1] + dyaw[i]  # Correctly apply delta yaw to the previous yaw
#         x_rec.append(x_rec[-1] + dx[i] * np.cos(new_yaw) - dy[i] * np.sin(new_yaw))
#         y_rec.append(y_rec[-1] + dx[i] * np.sin(new_yaw) + dy[i] * np.cos(new_yaw))
#         z_rec.append(z_rec[-1] + dz[i])
#         yaw_rec.append(new_yaw)
    
#     reconstructed_trajectories[file] = (np.array(x_rec), np.array(y_rec), np.array(z_rec), np.array(yaw_rec))

# # Plot the actual trajectories
# fig = plt.figure(figsize=(12, 6))
# ax = fig.add_subplot(121, projection='3d')
# ax.set_title("Actual Robot Trajectories")
# ax.set_xlabel("X")
# ax.set_ylabel("Y")
# ax.set_zlabel("Z")

# for file, (x, y, z, yaw) in trajectories.items():
#     ax.plot(x, y, z, label=file)
#     ax.quiver(x, y, z, np.cos(yaw), np.sin(yaw), np.zeros_like(yaw), length=0.1, color='r')
# ax.legend()

# # Plot the reconstructed trajectories
# ax2 = fig.add_subplot(122, projection='3d')
# ax2.set_title("Reconstructed Robot Trajectories")
# ax2.set_xlabel("X")
# ax2.set_ylabel("Y")
# ax2.set_zlabel("Z")

# for file, (x_rec, y_rec, z_rec, yaw_rec) in reconstructed_trajectories.items():
#     ax2.plot(x_rec, y_rec, z_rec, label=file)
#     ax2.quiver(x_rec, y_rec, z_rec, np.cos(yaw_rec), np.sin(yaw_rec), np.zeros_like(yaw_rec), length=0.1, color='b')
# ax2.legend()

# plt.show()
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import io
import cv2
import hashlib

os.environ["QT_QPA_PLATFORM"] = "offscreen"
# data_dir = "/home/javier/Desktop/jatucker/10_24_penguin_grasp_new_25/data/chunk-000"
data_dir = "/home/javier/Downloads/poop/"
output_dir = "logs"
output_dir = os.path.join(output_dir, data_dir.split("/")[0])
os.makedirs(output_dir, exist_ok=True)

# List parquet files
data_files = sorted([f for f in os.listdir(data_dir) if f.endswith(".parquet")])

def record_indices():
    import json

    error_log = {}

    for idx, file in enumerate(data_files):
        file_path = os.path.join(data_dir, file)
        print(f"\nReviewing: {file_path}")

        # Show the GIFs and trajectory image
        for stream_key in ['image', 'wrist_image', '3pov_1', '3pov_2']:
            gif_path = os.path.join(output_dir, f"{stream_key}_{idx:03d}.gif")
            print(f"Open: {gif_path}")

        plot_path = os.path.join(output_dir, f"trajectory_{idx:03d}.png")
        print(f"Open: {plot_path}")

        # Ask user for bad indices
        bad_indices = input(f"Enter bad gripper indices for episode {idx} (comma-separated), or press enter if none: ")
        if bad_indices.strip():
            error_log[file] = [int(i) for i in bad_indices.split(',') if i.strip().isdigit()]

    # Save bad indices to a file
    with open("gripper_error_indices.json", "w") as f:
        json.dump(error_log, f, indent=2)


def load_parquet_data(file_path):
    return pd.read_parquet(file_path)

def decode_image_column(images_column):
    """Decode compressed image byte arrays using OpenCV, return as PIL Images."""
    frames = []
    for entry in images_column:
        img_bytes = entry['bytes']
        if isinstance(img_bytes, bytes):
            np_arr = np.frombuffer(img_bytes, np.uint8)
            img_rgb = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)  # BGR image
            # img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert to RGB
            frame = Image.fromarray(img_rgb.copy())
            frames.append(frame)
        else:
            raise ValueError("Image data is not in byte format.")
    return frames

def hash_bytes(b):
    return hashlib.md5(b).hexdigest()

def compare_columns(df1, df2, key):
    """Compare any non-image column"""
    if key not in df1.columns or key not in df2.columns:
        return False
    arr1 = np.array(df1[key].tolist())
    arr2 = np.array(df2[key].tolist())
    return np.allclose(arr1, arr2, atol=1e-6)

def compare_image_columns(df1, df2, key):
    """Compare image byte columns by hashing the byte content"""
    if key not in df1.columns or key not in df2.columns:
        return False

    hashes1 = [hash_bytes(row['bytes']) for row in df1[key]]
    hashes2 = [hash_bytes(row['bytes']) for row in df2[key]]
    
    return hashes1 == hashes2

def debug_parquets():
    file1 = os.path.join(data_dir, "episode_000000.parquet")
    file2 = os.path.join(data_dir, "episode_000001.parquet")

    df1 = load_parquet_data(file1)
    df2 = load_parquet_data(file2)

    # 1. Compare number of rows
    print(f"Same length: {len(df1) == len(df2)}")

    # 2. Compare states/actions
    for key in ['state', 'actions']:
        print(f"{key} identical: {compare_columns(df1, df2, key)}")

    # 3. Compare image streams
    for key in ['image', 'wrist_image', '3pov_1', '3pov_2']:
        result = compare_image_columns(df1, df2, key)
        print(f"{key} image data identical: {result}")

# debug_parquets()

# input()

for idx, file in enumerate(data_files):
    file_path = os.path.join(data_dir, file)
    print(file_path)
    data = load_parquet_data(file_path)
    
    # Decode and save image streams as GIFs
    for stream_key in ['image', 'wrist_image', '3pov_1', '3pov_2']:
        if stream_key in data.columns:
            try:
                frames = decode_image_column(data[stream_key].copy(deep=True))
                gif_path = os.path.join(output_dir, f"{stream_key}_{idx:03d}.gif")
                frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=100, loop=0)
                print(f"Saved GIF: {gif_path}")
            except Exception as e:
                print(f"Error processing {stream_key} in {file}: {e}")

    # Extract and plot state: (x, y, z, yaw)
    state = np.stack(data["state"].values)
    x, y, z, yaw = state[:, 0], state[:, 1], state[:, 2], state[:, 3]

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(x, y, z, label=f"Trajectory {idx}")
    ax.set_title(f"Trajectory from file {idx}")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.legend()

    plot_path = os.path.join(output_dir, f"trajectory_{idx:03d}.png")
    plt.savefig(plot_path)
    plt.close()
    print(f"Saved trajectory plot: {plot_path}")

    actions = np.stack(data["actions"].values)
    action_xyz = actions[:, :3]  # x, y, z deltas

    initial_xyz = state[0, :3]
    cumulative_xyz = np.cumsum(action_xyz, axis=0) + initial_xyz
    print(f"STATE MINUS CUMULATIVE: {np.linalg.norm(state[:, :3] + cumulative_xyz)}")
    x_act, y_act, z_act = cumulative_xyz[:, 0], cumulative_xyz[:, 1], cumulative_xyz[:, 2]

    fig_act = plt.figure()
    ax_act = fig_act.add_subplot(111, projection='3d')
    ax_act.plot(x_act, y_act, z_act, label=f"Action Trajectory {idx}", color='orange')
    ax_act.set_title(f"Action-based Trajectory from file {idx}")
    ax_act.set_xlabel("X")
    ax_act.set_ylabel("Y")
    ax_act.set_zlabel("Z")
    ax_act.legend()

    action_plot_path = os.path.join(output_dir, f"action_trajectory_{idx:03d}.png")
    plt.savefig(action_plot_path)
    plt.close()
    print(f"Saved action-based trajectory plot: {action_plot_path}")


    # record_indices()