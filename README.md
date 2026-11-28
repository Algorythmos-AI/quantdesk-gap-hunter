# quantdesk-gap-hunter

The Gap Hunter stock engine of QuantDesk: decision logic only. It reads market-data, reads its own state from the
gateway, and emits order intents. It never places an order, holds no key, and has no shadow, paper or dry-run mode.

## What runs

| Job (`jobs.yaml`) | Time (New York) | What |
|---|---|---|
| `gap-hunter-premarket` | 07:30 | waits for 09:25, builds the morning pool from market-data, saves `/data/gap_hunter/pool/<day>.json` |
| `gap-hunter-session` | 08:30 | the session loop: selection at the open, the entry rule each minute, the exit, the end-of-day checks |

`python -m quantdesk_gap_hunter {session|premarket|health|reset-latch}`. Exit status: 0 complete, 1 incomplete (not
flat, not verified, a journal row or intent lost, no pool), 2 refused to start (broken journal chain, contracts).

## Layout and port map

| Production path (trading-lab-research@96b66c09) | Module here |
|---|---|
| `live/runner_s.py` (decisions) | `decision.py` (pure step), `session.py` (loop), `selection.py`, `plan.py`, `view.py` |
| `live/runner_s.py` rotation shadow | not shipped (shadow mode) |
| `live/setups_live.py`, `live/scan_s.py` | `setups_live.py`, `scan_s.py` |
| `scanner/*` | `scanner/{gap_hunter,ranking,intraday,checklist,quality,corpactions,catalyst}.py`, `pool_build.py` |
| `scripts/premarket_routine.py`, `build_pool.py`, `r3_run.py` (`ctx_for`) | `premarket.py`, `pool_build.py`, `setups_live.gap_context` |
| `risk/{stop_rule,execution_stops,virtual_account}.py` | `stop_rule.py`, `execution_stops.py`, `account.py` |
| `signals/*`, `backtest/engine.py` (`EntrySignal`, `size_position`) | `signals/*` |
| `live/runner_b.py` helpers | inlined in `decision.py` (`target_exit_limit`) and `session.py` (`measure_skew`, `with_deadline`); `times_from_clock` dropped (no calendar fallback) |
| `oms/*`, `brokers/*` | not here: execution owns them |

Every ported file starts with `# Ported from trading-lab-research@96b66c09 <path>; changes: ...`.

## Interfaces (what this engine assumes of the others)

- **execution intent server**: POST `/v1/intents` on `/data/intents/gap_hunter.sock` (answer `status` accepted, duplicate
  or refused with `codes`) and POST `/v1/heartbeat` each poll. Idempotent on `intent_id`. Persisted in `intents.jsonl`
  before posting; an unanswered intent is posted again byte for byte while its own `ttl_s` lasts.
- **state read** (OPEN): execution has no read route for engines. The engine reads its `snapshot` entry and its
  `order_event`s through quantdesk-api (`/snapshot/gap_hunter`, `/orders`); api GETs are signed (`GET /path?query`) and
  the signing is not built here yet. Until it is, the read fails closed (`ok=False`: entries off, no position is
  assumed closed).
- **market-data** (`docs/api.md` there): `/quote/{symbol}` (only `usable: true` is a quote), `/bars?symbol=`,
  `/halt/{symbol}`, `/calendar`, `/health`. The pool build also needs a listed-stock universe, shares outstanding and
  headlines, which market-data does not serve; their paths are optional config and the build refuses without them.
- **pages** go through core's alert relay (`QD_ALERT_RELAY_URL`).

## Decisions, replays and sizing

`qty` in an intent is a proposal sized from the engine's budget book (`budget_usd`); the gateway sizes on the real
account and `risk.max_loss_usd` (quantity times limit minus stop) is binding. `decision_record: QD-DEC-nnnn` in the
config is the owner's flag that the authorising record is accepted; empty means no entry. Orders are never cancelled
by the engine: an entry lives one minute (`ttl_s`) and a withdrawn entry is simply not sent again.

`quantdesk_gap_hunter.decider:factory` is the golden-replay decider (`docs/replay-plan.md`). Quote rule: the decision
for minute M is taken at M plus 5 s with the newest quote at or before that time.

## Never

Places an order, holds or reads a key, reads a broker, adopts a position it did not open, runs a shadow or paper path,
reads a headline into a journal or page, falls back to another feed or a weekday calendar.
