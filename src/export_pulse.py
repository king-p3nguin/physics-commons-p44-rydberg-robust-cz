#!/usr/bin/env python3
"""Export a (T, M, phi[]) or (T, M, dt[], phi[]) pulse to exact integer submission/pulse.json."""
import json
import math
import sys
from pathlib import Path


def quantize_unit_circle(phi: float, Q: int) -> tuple[int, int]:
    """Return integer (x, y) with x*x + y*y <= Q*Q closest to Q*(cos phi, sin phi)."""
    c = math.cos(phi)
    s = math.sin(phi)
    x = int(round(c * Q))
    y = int(round(s * Q))
    # Shrink by 1 ULP toward origin until strictly inside or on circle x^2 + y^2 <= Q^2
    Q2 = Q * Q
    while x * x + y * y > Q2:
        if abs(x) >= abs(y):
            x -= 1 if x > 0 else -1
        else:
            y -= 1 if y > 0 else -1
    assert x * x + y * y <= Q2
    return x, y


def load_pulse_txt(path: Path):
    lines = [l.strip() for l in path.read_text().splitlines() if l.strip()]
    header = lines[0].split()
    T = float(header[0])
    M = int(header[1])
    rows = lines[1:]
    assert len(rows) == M, f"Expected {M} rows, got {len(rows)}"
    dts = []
    phis = []
    for row in rows:
        parts = row.split()
        if len(parts) == 1:
            dts.append(T / M)
            phis.append(float(parts[0]))
        else:
            dts.append(float(parts[0]))
            phis.append(float(parts[1]))
    return T, dts, phis


def export_json(in_path: Path, out_path: Path, Q: int = 10**15):
    T, dts, phis = load_pulse_txt(in_path)
    segments = []
    for dt, phi in zip(dts, phis):
        d_int = int(round(dt * Q))
        if d_int <= 0:
            continue
        x, y = quantize_unit_circle(phi, Q)
        segments.append([d_int, x, y])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"scale": Q, "segments": segments}
    out_path.write_text(json.dumps(payload, separators=(",", ":")))
    total_d = sum(s[0] for s in segments)
    print(f"Wrote {out_path}: M={len(segments)}, Q={Q}, T_exact={total_d}/{Q} = {total_d/Q:.12f}")


if __name__ == "__main__":
    in_p = Path(sys.argv[1])
    out_p = Path(sys.argv[2])
    Q = int(sys.argv[3]) if len(sys.argv) > 3 else 10**15
    export_json(in_p, out_p, Q)
