#!/bin/bash

# Start all three processes in background
python3 control.py &
PID1=$!
python3 gripper_control.py &
PID2=$!
python3 rc_gripper_toggle.py &
PID3=$!

# Kill all on Ctrl+C
trap "echo 'Caught Ctrl+C, killing processes...'; kill $PID1 $PID2 $PID3; wait; exit" SIGINT

# Wait for all
wait
