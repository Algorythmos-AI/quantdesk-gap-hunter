# Replay plan.json (gap_hunter)

```json
{"calendar": {"open": "09:30", "close": "16:00", "next_session": "2026-11-23"},
 "switched_on": ["rotation"], "budget_usd": 600,
 "pool": {"day": "2026-11-20", "rows": [ {"symbol": "...", "date": "2026-11-20", "price_0925": 5.0, "...": "..."} ],
          "pm_bars": {"SYM": [{"t": "...", "o": 1, "h": 1, "l": 1, "c": 1, "v": 1}]}},
 "funnel": {"tier1_max": 20, "tier2_max": 4, "weights": {}, "subscores": {}}}
```
Pool row columns: `pool_build.ROW_COLUMNS` (no headline text). No fills exist in a replay: an entry rests until its short life
ends, and the day's attempt ends at the first closed bar that reaches the order's trigger. Execution notes emitted:
`oto_stop_leg`, `buying_power_sizing` (QD-DEC-0001).
