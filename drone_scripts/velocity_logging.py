# export_setpoints_from_ulog.py
# Usage: python export_setpoints_from_ulog.py <log.ulg>
# pip install pyulog

import sys, csv, math
from pyulog import ULog

CANDIDATES = ["trajectory_setpoint", "vehicle_local_position_setpoint"]

def pick_msg(ulog, names):
    for n in names:
        for m in ulog.data_list:
            if m.name == n:
                return m
    return None

def get_arr(d, k):
    a = d.get(k)
    return a if a is not None else None

def main():
    if len(sys.argv) < 2:
        print("Usage: python export_setpoints_from_ulog.py <log.ulg>")
        sys.exit(1)

    u = ULog(sys.argv[1])

    msg = pick_msg(u, CANDIDATES)
    if msg is None:
        print("Could not find any of:", CANDIDATES)
        print("Available topics and fields:")
        for m in u.data_list:
            print(" -", m.name, list(m.data.keys()))
        sys.exit(1)

    d = msg.data  # <-- dict: field_name -> numpy array

    ts = get_arr(d, "timestamp")
    vx = get_arr(d, "velocity[0]")
    vy = get_arr(d, "velocity[1]")
    vz = get_arr(d, "velocity[2]")
    yawspeed = get_arr(d, "yaw_rate")  # optional
    yaw = get_arr(d, "yaw")            # optional

    need = {"timestamp": ts, "vx": vx, "vy": vy, "vz": vz}
    missing = [k for k,v in need.items() if v is None]
    if missing:
        print(f"{msg.name} is missing required fields: {missing}")
        print("Fields present:", list(d.keys()))
        sys.exit(1)

    n = min(len(ts), len(vx), len(vy), len(vz))
    out = "flight_trajectory_log.csv"
    with open(out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["px4_ts_us","vx","vy","vz","yawspeed","yaw","frame"])  # NEU + CCW yaw
        for i in range(n):
            # PX4 logs in NED → convert to NEU
            vx_neu = float(vx[i])             # N -> N
            vy_neu = float(vy[i])             # E -> E
            vz_neu = -float(vz[i])            # D -> -U
            # yaw & yawspeed are CW+ in NED; flip for CCW+ in NEU if present
            ys_neu = ""
            if yawspeed is not None and i < len(yawspeed):
                ys = float(yawspeed[i])
                if not math.isnan(ys):
                    ys_neu = f"{-ys:.6f}"
            yaw_neu = ""
            if yaw is not None and i < len(yaw):
                yv = float(yaw[i])
                if not math.isnan(yv):
                    yaw_neu = f"{-yv:.6f}"
            wr.writerow([int(ts[i]), f"{vx_neu:.6f}", f"{vy_neu:.6f}", f"{vz_neu:.6f}", ys_neu, yaw_neu, "NEU"])

    print(f"Wrote {out} from topic '{msg.name}'")

if __name__ == "__main__":
    main()
