#!/usr/bin/env python3
"""gpumetrics.py - log an AMD APU's gpu_metrics (v2_1, as on the 7840HS) once a second as CSV.
  python3 gpumetrics.py [out.csv]        # default gpu-metrics.csv; Ctrl+C to stop
  python3 gpumetrics.py --dump           # print the raw table once
"""
import glob, struct, sys, time

def find():
    for p in sorted(glob.glob("/sys/class/drm/card*/device/gpu_metrics")):
        try:
            with open(p, "rb") as f:
                if len(f.read()) >= 4:
                    return p
        except OSError:
            pass
    sys.exit("no readable /sys/class/drm/card*/device/gpu_metrics")

def read(path):
    with open(path, "rb") as f:
        return f.read()

def hwmon_power(dev):
    for p in glob.glob(dev + "/hwmon/hwmon*/power1_average"):
        try:
            return round(int(open(p).read()) / 1e6, 1)
        except (OSError, ValueError):
            pass
    return "NA"

def decode(b, dev):
    size, fmt, rev = struct.unpack_from("<HBB", b, 0)
    if fmt != 2 or not 1 <= rev <= 4 or len(b) < 120:
        return None
    u = lambda o: struct.unpack_from("<H", b, o)[0]
    v = lambda o, d=1.0: "NA" if u(o) == 0xFFFF else round(u(o) / d, 2)
    cores = [u(8 + 2 * i) for i in range(8) if u(8 + 2 * i) != 0xFFFF]
    cpow = [u(48 + 2 * i) for i in range(8) if u(48 + 2 * i) != 0xFFFF]
    cclk = [u(88 + 2 * i) for i in range(8) if u(88 + 2 * i) != 0xFFFF]
    return {
        "hwmon_w": hwmon_power(dev),                       # the driver's own reading, for comparison
        "socket_w": v(40, 1000), "soc_w": v(44, 1000),
        "gfx_pow_raw": v(42 + 4), "cpu_pow_raw": v(42), "core_pow_raw_sum": sum(cpow) if cpow else "NA",
        "gfx_activity": v(28), "temp_gfx_c": v(4, 100), "temp_soc_c": v(6, 100),
        "temp_core_max_c": max(cores) / 100 if cores else "NA",
        "gfxclk_avg": v(64), "socclk_avg": v(66), "uclk_avg": v(68), "fclk_avg": v(70),
        "core_clk_avg": round(sum(cclk) / len(cclk)) if cclk else "NA", "core_clk_max": max(cclk) if cclk else "NA",
        "l3clk": v(104),
        "throttle": "0x%08x" % struct.unpack_from("<I", b, 108)[0],
    }

def main():
    path = find()
    dev = path.rsplit("/", 1)[0]
    b = read(path)
    size, fmt, rev = struct.unpack_from("<HBB", b, 0)
    print(f"{path}: gpu_metrics v{fmt}_{rev}, {size} bytes", file=sys.stderr)
    if "--dump" in sys.argv or decode(b, dev) is None:
        if decode(b, dev) is None:
            print("unknown layout: paste this dump", file=sys.stderr)
        for o in range(0, len(b), 16):
            print("%04x  %s" % (o, " ".join("%02x" % x for x in b[o:o + 16])), file=sys.stderr)
        return
    out = next((a for a in sys.argv[1:] if not a.startswith("--")), "gpu-metrics.csv")
    keys = list(decode(b, dev).keys())
    with open(out, "w") as f:
        line = "time," + ",".join(keys)
        print(line); f.write(line + "\n")
        while True:
            time.sleep(1)
            r = decode(read(path), dev)
            line = time.strftime("%H:%M:%S") + "," + ",".join(str(r[k]) for k in keys)
            print(line, flush=True); f.write(line + "\n"); f.flush()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
