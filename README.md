# Water-Taxi Fleet Simulation — Base Model

Simulation of an electric water-taxi fleet on the Rotterdam waterways (Maas and
surrounding harbours). An online **rolling-horizon dispatcher** assigns taxi
requests to vessels every 30 seconds. It has a **request lookahead** and a
**battery-charging policy** with a shared charging station.

This is the **base model**: one request per vessel at a time, no pooling, no
repositioning of idle vessels, no ferry duty. It is meant as a clean starting
point for testing new dispatch, pooling or charging strategies.

Developed as part of an MSc thesis at TU Delft (2026).

---

## Quick start

```bash
git clone <repo-url>
cd water-taxi-sim
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# put the four input files in data/ (see data/README.md), then:
python water_taxi_base_model.py
```

One run (3 days x 1 seed) takes a few minutes. Most of that time is spent building the H3 network.

## Repository layout

```
water-taxi-sim/
├── water_taxi_base_model.py   the model (single file, 17 numbered sections)
├── requirements.txt
├── data/                      input Excel files (see data/README.md)
├── reference_results/         results of a known-good run, for comparison
├── docs/                      background material (thesis chapter, etc.)
└── legacy/                    original thesis script with all strategies (reference only)
```

## What the model does

**1. Map** (Sections 2–6)
- Loads the waterway polygon and the stops. Stops drawn on land are moved into the water.
- Converts map units to metres using the real-world lon/lat bounding box.
- Covers the water with H3 hexagons (resolution 11) and links neighbouring hexagons unless the link crosses land.
- Computes shortest-path distance, time and energy between all stops (+10% realism factor).
- Places one charger (3 slots, 269 kW) at Hotel New York and starts 9 vessels at the most central stops.

**2. Demand** (Sections 7–8)
- Daily demand: Monday 150, Wednesday 500, Saturday 1000. The ferry share (20 / 20 / 25%) is removed, so the taxi demand is 120 / 400 / 750.
- Time of day: three Gaussian peaks (morning ~08:45, midday ~12:30, evening ~18:00) plus a small flat base.
- Origin and destination: P(i, j) ~ w_origin(i) · w_dest(j) · exp(−0.06 · travel_time).
  The weights blend a time-of-day pattern (morning residential → centre, evening the reverse) with company input:
  60% of rides in the centre, half of them at five main jetties.
- Group size: 1–5 passengers, peak at 3.
- 30% of requests are prebooked (known at the start of the day). 70% are on-demand (known 30 min before pickup).
- Pickup window: 15 min. Boarding and alighting take 3 min each.

**3. Simulation** (Sections 9–14). Every epoch (0.5 min):

| Step | Function | What happens |
|---|---|---|
| 1 | `advance_events` | finish pickups, drop-offs and charging that are due |
| 2 | `reveal_requests` | requests that became known turn *pending* |
| 3 | `expire_requests` | pending requests whose pickup window passed are lost |
| 4 | `apply_charging_policy` | idle vessels with a low battery go to the charger |
| 5 | `build_candidates` | all feasible (idle vessel, request) pairs |
| 6 | `assign_requests` | one request per vessel, maximising requests served |
| 7 | `commit_assignment` | update vessel and request states |
| 8 | log | fleet and request status for this epoch |

- **Lookahead:** the dispatcher only sees requests whose pickup is within 15 min. Prebooked vessels leave "just in time".
- **Charging:** a vessel must charge at SOC ≤ 20%, or when it only just has enough energy to reach the charger.
  The charge target is 100%. SOC can never drop below the 10% reserve; the run stops with an error if it does.
  If all 3 slots are busy, vessels queue first come, first served.
- **Feasibility:** pickup before the latest pickup time, and enough energy for the empty leg + the loaded leg
  + reaching the charger afterwards, all above the reserve.
- **Assignment:** maximum matching (Hungarian algorithm, `scipy`). It first maximises the number of requests assigned,
  then prefers earlier pickups. No solver licence is needed.

**4. Output** (Sections 15–16), written to `base_model_outputs/`
- `base_model_results.xlsx`, with sheets:
  - `kpis` (one row per day and seed);
  - `stops`, `charger`, `vessel_start` and the travel matrices;
  - per run: `req_*` (every request with its outcome), `ves_*` (vessel totals) and `epoch_*` (status per time step).
- Plots, if `MAKE_PLOTS = True`: map, stop weights, fleet status over the day, and battery SOC per vessel.

KPIs include:
- service rate (overall, prebooked, on-demand), expired requests, mean pickup delay and on-demand response time;
- fleet busy share, charging sessions, charger queue minutes and minimum SOC;
- energy use and the share of energy used for empty sailing.

## Changing things

| I want to… | Where |
|---|---|
| change fleet size, battery, charger, demand volumes, time windows | Section 1 (all settings) |
| change which days / seeds are run | `DAYS`, `REQUEST_SEEDS` in Section 1.6 |
| try a different dispatch rule | replace `assign_requests()` in Section 12 |
| add pooling | extend `build_candidates()` / `Candidate` (Section 12) and `advance_events()` (Section 13) |
| change the charging rule | `needs_charging()` in Section 10 |
| add repositioning of idle vessels | a new step between 7 and 8 in `run_rolling_horizon()` (Section 14) |

Units throughout: time in minutes after 07:00 (t = 0 is 07:00), distance in metres, energy in kWh, SOC in %.

## Reproducibility

- Requests are generated with fixed seeds (`REQUEST_SEEDS`). The same data and code give the same requests and the same KPIs.
- The demand generator gives exactly the same requests as the original thesis script, for the same seed.
- Compare a new setup against `reference_results/`.

## Known simplifications (base model)

- no pooling: one request per vessel at a time
- no ferry operation: vessels are not taken out of service during ferry windows (only the ferry share of demand is removed)
- no repositioning: idle vessels wait where their last trip ended
- berth capacities are stored per stop but not yet enforced in the simulation
- one vessel type (AirHull); more can be added in `VESSEL_SPECS`

These strategies exist in the original thesis code in `legacy/` and can be ported.

## Data note

Stop names, berth capacities and stop attractiveness are based on input from
Watertaxi Rotterdam. Check with the owner before making the data public.
