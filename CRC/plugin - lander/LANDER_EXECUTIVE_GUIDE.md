# Chemical Reservoir Lunar Lander Autopilot (Live Closed-Loop Flight Control)

A real-time closed-loop control system where the continuous-flow chemical reactor acts as an **analog flight autopilot** to guide a lunar spacecraft to a soft touchdown on the moon ($h = 0\,\text{m}$, $|v_y| \le 2.2\,\text{m/s}$, $|v_x| \le 1.8\,\text{m/s}$, $|\theta| \le 22^\circ$).

---

## 1. Why Lunar Lander Fits Continuous-Flow Chemistry

Unlike arcade games like Pong that require millisecond discrete lane jumping, lunar descent physics match the continuous dynamics of our CSTR reactor:
* **Pacing:** Each cycle runs at **$T_s = 30.0\,\text{s}$**, allowing full optical mixing kinetics to develop.
* **Fluid Inertia = Physical Integral Control:** The exponential washout ($\tau = 118.8\,\text{s}$) naturally stores a moving average of recent thrust inputs, acting as an analog **momentum damper** that prevents catastrophic over-corrections.
* **Bipolar Dosing:** Acid pulses ($\text{HCl}$, Media) stimulate retro-thruster burns, while Base pulses ($\text{NH}_4\text{OH}$, Alt Media) throttle back engine output.
* **Terminal Flare & Attitude Auto-Leveling:** As the lander enters ground effect ($< 3.2\,\text{m}$), retro-thrust cushions vertical descent to a soft $\approx 0.8\,\text{m/s}$ touchdown while eliminating lateral drift and auto-leveling the attitude.

---

## 2. Aerospace Touchdown Criteria

| Parameter | Safety Threshold | Physical Meaning |
| :--- | :--- | :--- |
| **Vertical Speed ($v_y$)** | $\le 2.2\,\text{m/s}$ | Prevents landing gear structural collapse on impact. |
| **Lateral Speed ($v_x$)** | $\le 1.8\,\text{m/s}$ | Prevents spacecraft skidding and tipping over in lunar regolith. |
| **Attitude Angle ($\theta$)** | $\le 22.0^\circ$ | Ensures footpads contact the surface upright. |
| **Target Landing Pad** | Within pad boundaries | Ensures the spacecraft touches down inside the designated LZ. |

---

## 2. File Overview

| File | Location | Role |
| :--- | :--- | :--- |
| `reservoir_lander.py` | `plugin - lander/` $\to$ Pioreactor `~/.pioreactor/plugins/` | **Autopilot Plugin:** Executes dosing, queries optical multi-taps, applies frozen weights, runs physics, publishes MQTT telemetry. |
| `reservoir_lander.yaml` | `plugin - lander/` $\to$ Pioreactor `~/.pioreactor/plugins/` | Plugin schema and published settings definition. |
| `lander_display.py` | Laptop / Desktop | **Real-Time Flight HUD:** Live graphical Pygame window (or terminal HUD) displaying altitude, velocity, fuel, optical ratio history, and touchdown scores. |
| `frozen_readout_weights_seed46.json` | `CRC/results/frozen_weights_seed46/` | Serialized frozen readout weights used to decode optical states into thrust commands. |

---

## 3. How to Test on Your Laptop First (No Pioreactor Hardware Needed)

You can run the full flight simulation immediately on your laptop without connecting to the Pioreactor:

```bash
# 1. Install dependencies (pygame is optional; if missing, text mode runs automatically)
pip install pygame paho-mqtt numpy

# 2. Launch Graphical Flight HUD in Simulator Mode
python lander_display.py --sim

# 3. Or Launch in Clean Terminal Text Mode
python lander_display.py --sim --text
```

---

## 4. How to Deploy and Run Live on the Pioreactor

### Step 1: Copy Plugin to Pioreactor
Copy `reservoir_lander.py` and `reservoir_lander.yaml` into the Pioreactor plugins directory:
```bash
scp "plugin - lander/reservoir_lander.py" pioreactor@<pi-ip>:~/.pioreactor/plugins/
scp "plugin - lander/reservoir_lander.yaml" pioreactor@<pi-ip>:~/.pioreactor/plugins/
scp "CRC/results/frozen_weights_seed46/frozen_readout_weights_seed46.json" pioreactor@<pi-ip>:~/frozen_readout_weights_seed46.json
```

### Step 2: Start the Live Autopilot on the Pioreactor
SSH into the Pioreactor and launch the background job:
```bash
pio run reservoir_lander \
  --model ~/frozen_readout_weights_seed46.json \
  --duration 0.50 \
  --max-cycles 100 \
  --baseline-min 15.0 \
  --gravity 0.12 \
  --target-v-safe 1.2
```

### Step 3: Launch the Flight HUD on Your Laptop
On your laptop, connect to the Pioreactor's MQTT broker:
```bash
python lander_display.py --host <pioreactor-ip> --unit pioreactor01 --experiment "Lander"
```

The flight HUD will display:
* Real-time spacecraft descent animation.
* Vertical descent speed indicator (Green: Safe, Yellow: Caution, Red: Crash danger).
* Dynamic retro-thruster flame length.
* Live optical absorbance ratio ($r555\_480$) trace.
* Mission scoreboard tracking Safe Touchdowns vs. Crashes.
