# Reservoir Egg Catcher

This is a turn-based egg-catching game controlled by chemical reservoir states. The egg falls vertically under one hen; there is no horizontal egg drift. The basket moves at most one lane per decision to catch the egg before it hits the floor.

The controller supports both a **5-lane monotonic chemical encoding** (recommended) and the legacy **3-lane relative-pair encoding**.

---

## 5-Lane Monotonic Chemical Encoding

In 5-lane mode, the hen's position directly maps to a distinct, monotonic point along the Methyl Orange pH / color spectrum:

| Lane | Name | Chemical Dose | Dye State | Spectral Response |
|:---:|:---:|:---:|:---:|:---:|
| **0** | **Far Left** | 0.40 mL Acid (0.00 Base) | Acid excess (Red) | Strong absorption decrease at 555 nm |
| **1** | **Mid Left** | 0.20 mL Acid (0.00 Base) | Mild acid (Red-Orange) | Moderate absorption decrease at 555 nm |
| **2** | **Center** | 0.20 mL Acid + 0.20 mL Base | Balanced (Orange) | Equivalence baseline near zero change |
| **3** | **Mid Right** | 0.00 Acid + 0.20 mL Base | Mild base (Yellow-Orange) | Moderate absorption increase at 555 nm |
| **4** | **Far Right** | 0.00 Acid + 0.40 mL Base | Base excess (Bright Yellow) | Strong absorption increase at 555 nm |

### Advantages of 5-Lane Mode:
1. **Strong Physical Separability:** Leverages the full absorbance transition of Methyl Orange rather than small, noisy incremental base shifts.
2. **Readout-Driven Basket:** The basket does not dose; its movement is purely steered by the reservoir readout classifying the hen's position.
3. **Fewer dosing steps:** Acid-only and base-only lanes require one dose and skip the inter-dose wait. The readout still averages three fresh scans after that dose.

---

## Desktop Simulation & Visual Display

Run the graphical Pygame simulator locally:

```bash
# Test 5-lane game with rule-based reference controller
python CRC/egg_catcher/egg_catcher_display.py --sim --lanes 5

# Test headless simulation
python CRC/egg_catcher/simulate.py --lanes 5 --eggs 20

# Test legacy 3-lane simulation
python CRC/egg_catcher/egg_catcher_display.py --sim --lanes 3
```

---

## Pioreactor Controller Deployment

1. Copy the plugin files to the Pioreactor:
```bash
scp "CRC/plugin - egg catcher/reservoir_egg_catcher.py" pioreactor@pioreactor02.local:~/.pioreactor/plugins/
scp "CRC/plugin - egg catcher/reservoir_egg_catcher.yaml" pioreactor@pioreactor02.local:~/.pioreactor/plugins/
```

2. Start the AS7341 scanning and continuous carrier flow.

3. Fit/export the five-lane model from the calibration records. This export includes the dose mapping required by the plugin:
```bash
python CRC/egg_catcher/analyze_session.py \
  --records CRC/egg_catcher/egg_5lane_calibration_records_2511.csv \
  --out CRC/egg_catcher/egg_action_readout_5lane.json
```

4. Copy the plugin and fitted model to the Pioreactor, then run the game:
```bash
scp "CRC/plugin - egg catcher/reservoir_egg_catcher.py" pioreactor@pioreactor02.local:~/.pioreactor/plugins/
scp "CRC/plugin - egg catcher/reservoir_egg_catcher.yaml" pioreactor@pioreactor02.local:~/.pioreactor/plugins/
scp CRC/egg_catcher/egg_action_readout_5lane.json pioreactor@pioreactor02.local:~/.pioreactor/plugins/
pio run reservoir_egg_catcher \
  --model /home/pioreactor/.pioreactor/plugins/egg_action_readout_5lane.json \
  --lanes 5 --max-eggs 10 --steps-per-egg 4 --hen-mode random --seed 53 \
  --baseline-min 2.0 --observe-delay-s 5 --inter-dose-s 30 \
  --washout-timeout-s 600 --baseline-tolerance 0.005 --recovery-scans 3 \
  --unit pioreactor02 --experiment "Egg Catcher 5-Lane"
```

Four decisions per egg permit an edge-to-edge catch in the five-lane game. Each decision averages three fresh AS7341 scans after each nonzero dose; when both reagents are used, their doses are separated by `--inter-dose-s`. The per-decision baseline and R555/480 recovery checks are applied before the next decision.

5. Connect the live graphical display on your laptop:
```bash
python CRC/egg_catcher/egg_catcher_display.py \
  --host pioreactor02.local --unit pioreactor02 --experiment "Egg Catcher 5-Lane"
```

---

## Legacy 3-Lane Calibration and Readout Fitting

For the earlier 3-lane relative-pair setup:
1. Dose schedule in `specified pump dosing/egg_target_calibration_grid_3x3_5rep.csv`.
2. Export calibration records to `egg_calibration_records.csv`.
3. Fit the linear 3-class readout (specify `--lanes 3`):
```bash
python CRC/egg_catcher/train_readout.py \
  --lanes 3 --records egg_calibration_records.csv \
  --out CRC/egg_catcher/egg_action_readout_3lane.json
```
4. Run Pioreactor with `--lanes 3 --model egg_action_readout_3lane.json`.
