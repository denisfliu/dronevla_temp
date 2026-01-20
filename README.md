# DroneVLA

**Vision-Language-Action Control for Autonomous Drones**


## Project Structure

```
dronevla_temp/
├── run_policy.py              # Main entry point for running policies
├── run_inpainting.py          # Entry point for data inpainting pipeline
│
├── policy_nodes/              # ROS2 policy execution nodes
│   ├── common.py              # Shared infrastructure (subscribers, publishers, clients)
│   ├── policy_node_rtc2.py    # Real-Time Chunking policy (recommended)
│   ├── policy_node_act.py     # ACT policy execution
│   ├── policy_node_openloop.py# Open-loop action playback
│   ├── policy_node_replay.py  # Dataset replay for debugging
│   └── utils/                 # Visualization and status display utilities
│
├── openpi_client/             # Policy server client library
│   ├── websocket_client_policy.py  # WebSocket client for remote inference
│   ├── image_tools.py         # Image preprocessing utilities
│   ├── msgpack_numpy.py       # Efficient numpy serialization
│   └── runtime/               # Agent-environment runtime loop
│
├── drone_scripts/             # On-drone control scripts
│   ├── velocity_control.py    # PX4 offboard velocity control bridge
│   ├── gripper_control.py     # Gripper servo control
│   └── control.py             # Main drone control coordinator
│
├── data_collection/           # Demonstration recording
│   ├── data_collection_lerobot.py  # Record to LeRobot datasets
│   ├── combine_lerobot_datasets.py # Merge multiple datasets
│   └── visualize_data.py      # Dataset visualization tools
│
├── data_inpainting/           # Human removal from training data
│   ├── inpainting_model.py    # YOLO + SAM + STTN/E2FGVI pipeline
│   ├── load_parquets.py       # Process parquet files
│   └── README.md              # Detailed inpainting documentation
│
└── rtc_debugging_scripts/     # Analysis and debugging tools
    ├── plot_rtc_trajectory.py # Visualize RTC action trajectories
    ├── sweep_prefix_horizon.py# Hyperparameter sweeps
    └── analyze_observation_freshness.py
```

---

## Quick Start

### Prerequisites

- **Python 3.10+**
- **ROS2 Humble** (or compatible distribution)
- **PX4 Autopilot** (for drone deployment)
- **CUDA GPU** (recommended for policy inference and inpainting)

### Installation

```bash
# Install Python dependencies
pip install numpy opencv-python scipy torch torchvision
pip install rclpy geometry_msgs sensor_msgs std_msgs cv_bridge
pip install websockets msgpack termcolor pygame tqdm pandas

# For data collection with LeRobot
pip install lerobot

# For inpainting (optional)
pip install ultralytics  # YOLOv8
```

### Running a Policy

```bash
# List available policies
python run_policy.py --list

# Run Real-Time Chunking policy
python run_policy.py rtc --task gate_nav --policy_host <server_ip> --policy_port 8000

# Run with custom prompt
python run_policy.py rtc --prompt "fly through the gate" --horizon 50 --execute_horizon 25

# Get help for a specific policy
python run_policy.py rtc --help
```

### Collecting Data

```bash
# Start data collection node
cd data_collection
python data_collection_lerobot.py

# Controls (pygame window must be focused):
#   'b' - Begin recording episode
#   'e' - End recording episode  
#   's' - Save all episodes to dataset
```

### Running Inpainting

```bash
# Configure datasets in run_inpainting.py, then:
python run_inpainting.py

# See data_inpainting/README.md for detailed setup
```

---

## Policy Execution Modes

### Real-Time Chunking (RTC) — `policy_node_rtc2.py`

The recommended policy execution mode for smooth continuous control:

- **Two-thread architecture**: Separate inference and execution threads
- **Overlapping chunks**: Execute `execute_horizon` steps while prefetching next chunk
- **Prefix attention guidance**: Uses previous chunk to guide new chunk generation
- **Dynamic inference delay**: Automatically adapts to measured latency

```bash
python run_policy.py rtc \
    --horizon 50 \
    --execute_horizon 25 \
    --prefix_attention_horizon 25 \
    --rate_hz 10 \
    --policy_host moraband
```

### Open-Loop — `policy_node_openloop.py`

Execute full action chunks without feedback:

```bash
python run_policy.py openloop --task gate_nav --horizon 50
```

### Replay — `policy_node_replay.py`

Replay recorded demonstrations for debugging:

```bash
python run_policy.py replay --dataset_path /path/to/dataset --episode_id 0
```

---

## Configuration

### RTC Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--horizon` | 50 | Action chunk length |
| `--execute_horizon` | 25 | Steps to execute per cycle |
| `--inference_delay` | 8 | Initial inference delay estimate (auto-updated) |
| `--prefix_attention_horizon` | 25 | Overlap for RTC guidance |
| `--rate_hz` | 10 | Action execution frequency |
| `--action_delay` | 0.12 | Delay between actions (seconds) |

### Policy Server Connection

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--policy_host` | moraband | Policy server hostname/IP |
| `--policy_port` | 8000 | Policy server port |

### Action Format

| Parameter | Description |
|-----------|-------------|
| `--absolute_actions` | Use absolute positions instead of deltas |
| `--legacy_actions` | Use legacy action format (negated deltas) |
| `--disable_yaw` | Disable yaw control |

---

## Data Format

### State Vector (7D)
```
[x, y, z, yaw, gripper, 0, 0]
```
- `x, y, z`: Position in meters (world frame)
- `yaw`: Heading in radians
- `gripper`: 0.0 (open) or 1.0 (closed)

### Action Vector (11D for collection, 7D for execution)
```
[Δx, Δy, Δz, Δyaw, Δgripper, 0, 0, cmd_vx, cmd_vy, cmd_vz, cmd_yaw_rate]
```

### Camera Inputs
- **Front camera**: 256×256 RGB
- **Wrist/down camera**: 256×256 RGB  
- **Third-person view**: 256×256 RGB (optional)

---

## ROS2 Topics

### Subscribed (Policy Nodes)
| Topic | Type | Description |
|-------|------|-------------|
| `/vrpn_mocap/fmu/pose` | PoseStamped | Drone pose from motion capture |
| `/hires_front_small_color` | Image | Front camera image |
| `/hires_down_small_color` | Image | Down/wrist camera image |
| `/camera1/image_compressed` | CompressedImage | Third-person view |
| `/gripper_state` | Float32 | Current gripper state |

### Published (Policy Nodes)
| Topic | Type | Description |
|-------|------|-------------|
| `/policy/cmd_vel` | TwistStamped | Velocity commands (NEU frame) |
| `/policy/gripper` | Float32 | Gripper commands |

### PX4 Interface (Velocity Control)
| Topic | Type | Description |
|-------|------|-------------|
| `/fmu/in/offboard_control_mode` | OffboardControlMode | Control mode |
| `/fmu/in/trajectory_setpoint` | TrajectorySetpoint | Velocity/position setpoints |

---

##  Human Inpainting Pipeline

Remove humans from training data to create cleaner demonstrations:

1. **Detection**: YOLOv8 detects humans in frames
2. **Segmentation**: SAM generates precise masks
3. **Inpainting**: E2FGVI or STTN fills removed regions

```bash
# Configure in run_inpainting.py
INPAINTING_METHOD = "e2fgvi"  # or "inpaint_anything"
DATASETS_TO_PROCESS = ["dataset_folder_name"]

# Run
python run_inpainting.py
```

See [`data_inpainting/SETUP.md`](data_inpainting/SETUP.md) for model download instructions.

---

## Debugging

### Action Logging

```bash
python run_policy.py rtc --log_actions --debug_observations
```

This saves detailed logs for post-hoc analysis.

### Observation Snapshots

```bash
python run_policy.py rtc --save_obs_snapshots
```

Saves camera images at each inference for debugging observation freshness.

### Visualization Scripts

```bash
# Plot RTC trajectories
python rtc_debugging_scripts/plot_rtc_trajectory.py --log_file action_log.jsonl

# Analyze observation timing
python rtc_debugging_scripts/analyze_observation_freshness.py
```

---