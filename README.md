# Interactive Transshipment Problem Solver

A Streamlit application for optimizing a three-echelon distribution network: **manufacturing plants → warehouses → retail points**. Dynamically configure facility counts, enter supply, demand, throughput capacities and route costs, solve with linear programming, explore visual analytics, and export reports.

## Features
- Dynamic counts: 1–12 plants, 1–12 warehouses, 1–15 retail points.
- Editable facility names, plant supplies, warehouse throughput capacities and retail demands.
- Separate plant-to-warehouse and warehouse-to-retail unit-cost matrices.
- Warehouse flow conservation and capacity constraints.
- Exact demand fulfillment by default; optional unmet demand with configurable penalty.
- SciPy `linprog` with HiGHS optimization.
- Flow heatmaps, stacked shipment charts, network map, Sankey diagram.
- Cost composition, cost contribution heatmaps, plant utilization, warehouse utilization and retail service analysis.
- Detailed route ledger, CSV and multi-sheet Excel exports.

## Mathematical model
Let `x[p,w]` be plant-to-warehouse flow, `y[w,r]` warehouse-to-retail flow, and optional `u[r]` unmet demand. Minimize:

`sum(p,w) cPW[p,w] x[p,w] + sum(w,r) cWR[w,r] y[w,r] + sum(r) q[r] u[r]`

Subject to:
- Plant supply: `sum(w) x[p,w] <= S[p]`
- Warehouse balance: `sum(p) x[p,w] = sum(r) y[w,r]`
- Warehouse throughput: `sum(p) x[p,w] <= K[w]`
- Retail demand: `sum(w) y[w,r] + u[r] = D[r]`
- All flows and unmet demand are non-negative.

If shortage is disabled, `u` is omitted and all demand must be met exactly. Plant supply is an upper bound, so unused supply is allowed.

## Run locally
Python 3.10+ recommended.

```bash
python -m venv .venv
pip install -r requirements.txt
streamlit run app.py
```

Open the URL printed by Streamlit, normally `http://localhost:8501`.

## Deploy on Streamlit Community Cloud
1. Push `app.py`, `requirements.txt`, and `README.md` to GitHub.
2. Create a new app in Streamlit Community Cloud.
3. Select the repository, branch, and `app.py` entry point.
4. Deploy. Dependencies are installed from `requirements.txt`.

## Suggested GitHub description
> Interactive Streamlit application for multi-echelon transshipment optimization from manufacturing plants through warehouses to retail points, with dynamic network configuration, linear programming, flow visualizations, and Excel/CSV reporting.

## Suggested GitHub topics
`transshipment-problem`, `network-flow`, `operations-research`, `supply-chain-optimization`, `linear-programming`, `streamlit`, `python`, `scipy`, `logistics`, `transportation-problem`

## Project files
- `app.py` — Streamlit interface, LP model, charts, and exports.
- `requirements.txt` — Python dependencies.
- `README.md` — setup, usage, deployment, and model scope.

## Assumptions and limitations
One homogeneous product, two route stages only, linear per-unit costs, continuous divisible flows, plant and warehouse capacities as upper bounds, and flow conservation at warehouses. Demand is exact by default; shortage is optional with a penalty. No direct plant-to-retail routes, multi-product planning, inventory carry-over, time periods, fixed facility costs, route activation costs, or integer truckload decisions are included. Validate model assumptions before operational use.

## Troubleshooting
- **Infeasible:** check total supply, total warehouse capacity, and whether routes can reach each retail point. Enable shortage if unmet demand is allowed.
- **Unused warehouse:** may be optimal if other routes are cheaper.
- **Zero capacity:** prevents use of that warehouse.
- **Unexpected objective:** verify both stages use consistent cost and quantity units.

Add a suitable license (for example MIT) before public distribution.
