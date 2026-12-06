# quantdesk-gap-hunter

The Gap Hunter stock engine of QuantDesk: decision logic only. It reads market-data, reads its own state from the
gateway, and emits order intents. It never places an order, holds no key, and has no shadow, paper or dry-run mode.

**Status: parked, not deployed (Options Clone goes live first).** The two jobs below do not run anywhere: `jobs.yaml`
is vendored to quantdesk-infra as `jobs/parked/gap-hunter.yaml`, where it stays until the owner un-parks the engine.
The core pin (`bf506f0`, v0.1.0) is bumped to v0.2.0 before un-parking. Even when deployed, the engine makes no entry
until the owner names an accepted record in `decision_record` (empty by default).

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

## Interfaces

- **execution** (`docs/engine-api.md` there), `http://execution:8000`, every request HMAC-signed with core's signer: the
  key is `/run/secrets/qd_publish_key`, the key id is `services.execution.key_id` (a POST signs its body, a GET the
  request line). `POST /v1/intents` (202 accepted, 200 duplicate, 409/422/400 refused with codes, 401 retried later at a
  new second), `POST /v1/heartbeat` (every 5 s from a thread; 30 s of silence is kill 1), `GET /v1/state/gap_hunter` and
  `GET /v1/intents/{id}` for positions, fills and the "protected at broker" flag. Execution is all the engine needs to
  trade; quantdesk-api is not read. An intent is persisted in `intents.jsonl` before it is posted; an unanswered one is
  posted again byte for byte while its own `ttl_s` lasts.
- **Answers handled** (execution `docs/engine-api.md`): 202 accepted; 200 `duplicate` or `already_protected`; 503
  `OUTCOME_UNKNOWN` and 401 `REPLAYED`/`UNAUTHENTICATED` are re-posted (the same document, re-signed at a later
  second; never a new entry for the same idea); 422 is final, except an exit, flatten or protect refused with
  `BROKER_UNREADABLE`, `EXIT_FAILED` or `LEASE_*`, which is re-run on re-post. An entry refused with `OUTCOME_UNKNOWN`,
  `ENTITLEMENT_LOST` or `PAGE_LOST` does not spend the signal. `STOP_MOVE_DEFERRED` is never re-posted. An exit accepted
  with `"flat": false` is not resent wider: the engine reads the intent (state `working`) and waits.
- **State**: `GET /v1/state/gap_hunter` (`kill_state` int, `entries_off_codes` block entries while non-empty) and
  `GET /v1/intents/{id}` (each intent lists only the legs it caused; an entry also lists its OTO stop leg, state
  `oto_leg`; an `absent` entry is not read as cancelled and is never cached, since a late fill reopens it: if one fills
  after the engine gave up, the position is "unknown" and entries go off).
- **core pin**: `v0.1.0` is the pinned sha `bf506f0`.
- **withdrawing an entry**: a `kind: cancel` intent naming `target_intent_id`; the entry's short `ttl_s` stays as the
  backstop.
- **market-data** (`docs/api.md` there): `/quote/{symbol}` (only `usable: true` is a quote), `/bars?symbols=` (answer must
  carry `x-qd-feed: sip`), `/halt/{symbol}`, `/calendar`, `/health`; the pool build also uses `/assets`, `/corporate_actions`
  and `/news` (headlines are classified and dropped, never logged or stored).
- **shares outstanding** are the owner's: `/data/gap_hunter/shares_outstanding.json`, `{"SYMBOL": shares, ...}`
  (point-in-time figures from the owner's source, refreshed as they like). A name missing from it has an unknown float and
  fails the selection's hard filter; an absent or unreadable file stops the pool build (no entry that day).
- **catalyst phrases**: the owner's runtime file `paths.catalyst_rules` (restricted; never committed).
- **pages** go through core's alert relay (`QD_ALERT_RELAY_URL`).

## Decisions, replays and sizing

`qty` in an intent is a proposal sized from the engine's budget book (`budget_usd`); the gateway sizes on the real
account and `risk.max_loss_usd` (quantity times limit minus stop) is binding. `decision_record: QD-DEC-nnnn` in the
config is the owner's flag that the authorising record is accepted; empty means no entry. An entry
lives one minute (`ttl_s`) and is carried on by new short intents while the order is wanted; withdrawing it sends a cancel intent.

`quantdesk_gap_hunter.decider:factory` is the golden-replay decider (`docs/replay-plan.md`). Quote rule: the decision
for minute M is taken at M plus 5 s with the newest quote at or before that time.

## Branches and releases

`integration` is the default branch: branch from `origin/integration`, open the PR into `integration`, let the `ci`
checks (`test`, `image`) pass, squash-merge. `main` is the release branch: it takes only a release PR from
`integration`, merged by the owner with a merge commit, never squashed. No release has been cut yet (`main` holds the
initial README stub), and none is due while the engine is parked. Once deployed, the host would run the image by digest
from the integration `ci` run, so `main` does not change what runs; the first release waits on the `qd-deploy-notify`
decision in quantdesk-infra (it compares the host against the `:main` tag).

## Never

Places an order, holds or reads a key, reads a broker, adopts a position it did not open, runs a shadow or paper path,
reads a headline into a journal or page, falls back to another feed or a weekday calendar.

## Owner switches, the engine key and half days

- **Config overlay.** The image bakes `config/gap_hunter.yaml`. The owner's file named by `QD_GAP_HUNTER_CONFIG`
  (mounted, e.g. `/data/gap_hunter/overlay.yaml`) is applied on top and may set only `decision_record` and
  `paths.{catalyst_rules,shares_file,entries_off_file}`; any other key refuses to start (`CONFIG_OVERLAY_KEY`).
  Example: `decision_record: QD-DEC-0007` and `paths: {shares_file: /data/gap_hunter/shares_outstanding.json}`. This is
  how the owner turns entries on: with no record named, the engine places no entry.
- **One key id.** The engine uses `gap-hunter-1` (`services.execution.key_id`) for execution and for the api's alert
  relay. The owner registers that id in execution's `qd_engine_keys` and in the api's `scopes.json` with `alerts` plus
  the ingest scopes.
- **Half days.** The engine's times are all relative to the calendar's close (no entry in the last 30 minutes, flatten
  from close-10, market-style exit at close-5, flat check at close-2), so an early close moves them with it. The
  expiry-day rule (no openings close-90, flat close-75, do-not-exercise close-65 on an early close) belongs to the
  options engine; this stock engine holds no option and has no expiry rule.
