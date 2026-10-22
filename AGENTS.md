# AGENTS.md — eml-ice40-cybenko

Two tracks: EML expression-tree basin selection (A/B) and iCE40 hardware realization of snapped `exp`/`ln` (C). Correctness signal is `post_snap_loss < 0.01` plus `valid_snap == 1`, not pre-snap `final_loss`.

## Commands

```powershell
pip install -e ".[dev]"
python examples/quickstart.py
python -m pytest tests/ -q

python -m hardware.run_poc          # RTL + error report; no FPGA toolchain
python -m hardware.sim_check        # needs iverilog
python -m hardware.build_icestick   # needs OSS CAD Suite on PATH
```

## Work rules

- Track A/B claims are training/recovery rates. Track C claims are bit-exact RTL vs `hardware/fixed_point.py` (and on-silicon when flashed).
- Released CSVs: use `post_snap_loss` and `valid_snap`, never `final_loss`, as the validity columns.
- Do not change locked `results/` receipts or published paper artifacts without the user's word.

## Pointers

- `README.md` — purpose and status
- `CLAUDE.md` — command catalog, CSV columns, hardware flow
- `hardware/HARDWARE.md` — numeric design and Windows flash gotchas
- `STATUS.md` — version anchors
- `CITATION.cff` / `ZENODO.md` — cite / DOI map
