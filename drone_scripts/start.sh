#!/bin/bash
ros2 run voxl_mpa_to_ros2 voxl_mpa_to_ros2_node &

# Wait for systemctl restart before running uart_rc.py
systemctl restart voxl-px4 # && python3 uart_rc_ros.py && python3 rc_channels.py

# Start all three processes in background
python3 uart_rc_ros.py &
PID1=$!
python3 rc_channels.py &
PID2=$!

# Kill all on Ctrl+C
trap "echo 'Caught Ctrl+C, killing processes...'; kill $PID1 $PID2; wait; exit" SIGINT

# Wait for all
wait


#python3 uart_rc.py &

#sspython3 gripper_control.py