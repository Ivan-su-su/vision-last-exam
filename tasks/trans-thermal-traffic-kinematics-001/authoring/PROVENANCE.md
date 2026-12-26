# Provenance & Anti-Shortcut Audit — `trans-thermal-traffic-kinematics-001`

## 1. Matrix Coverage
- **Domain:** `D06 Transportation & Aerospace`
- **Capability:** `II. Hyper-Capacity` (`0` tasks in `D06 × II. Hyper-Capacity × silent_video` in `v0.1`)
- **Modality:** `silent_video` (`6` silent `640x512` `25 fps` `6.0 s` LWIR thermal MP4 clips, `0` audio streams, `strict_zero_face`)

## 2. Upstream Dataset & License
- **Source:** DARTS Thermal Traffic Monitoring Dataset (`marviiinnn123/DARTS-thermal`, Smart Urban Mobility Laboratory, University of South Florida; 200-ft AGL aerial LWIR recordings over Florida Interstates I-75 and I-275).
- **License:** `CC-BY-4.0` (attributed in `NOTICE`).
- **Physical Calibration:** Metric ground scale (`m/px`) is anchored to standard US Interstate `3.658 m` (`12 ft`) lane width and provided explicitly per clip in `/workspace/roadway_calibration.json`.

## 3. Anti-Leakage & Anti-Shortcut Design
- **Airborne ego-motion rank inversion:** Three clips cruise with `drone_speed_kmh > 0` (`+12.8` to `+15.7 km/h`) and three cruise with `drone_speed_kmh < 0` (`-16.7` to `-18.1 km/h`). Naive uncompensated image-plane tracking confuses drone airspeed with traffic speed—for example, `highway_06` (`22.0 km/h`, opposing drone) appears `2.4x` faster in raw image coordinates than `highway_01` (`30.1 km/h`, co-directional drone), inverting the true ground-speed ranking (`highway_03 < highway_06 < highway_01 < highway_05 < highway_02 < highway_04`).
- **Balanced regimes & sanitized media:** Exactly `2` `queued_jam`, `2` `moderate_flow`, and `2` `free_flow` clips encoded with `-an -map_metadata -1 -fflags +bitexact` and visually audited to contain zero faces, zero readable plates, and zero burned-in telemetry.
