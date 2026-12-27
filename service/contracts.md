# Simulation service contracts

The API, the dispatcher, the Ray actors and the frontend agree on everything below. Pydantic models:
`service/models.py` (API) and `service/simcore/messages.py` (job request).

## Job request

`POST /jobs` with `{layout, team_size, episodes, seed?}`:

| Field | Rule |
|---|---|
| `layout` | 1–5 |
| `team_size` | 2–12 |
| `episodes` | 1 to the cap for the team size: 50 for N ≤ 6, 20 for N > 6 (from `docs/simcore_benchmark.md`) |
| `seed` | optional; the server picks one when it is missing and stores it with the job |

Answers: `201` with the job, `422` for an invalid request, `429` (with `Retry-After`) when `SIM_MAX_QUEUE` jobs are
already queued.

`GET /config` returns the same limits for the page: `{layouts, min_team, max_team, episode_caps: [{max_team_size,
max_episodes}]}`.

A queued job also has `queue_position` (1 = next) in `GET /jobs` and `GET /jobs/{id}`.

## Choosing the episode to watch

`POST /jobs/{id}/focus` with `{episode}` (from 0): `202`, or `404` unknown job, `409` job not running, `422` no such
episode. The stream switches within 0.2 s of simulation work; a viewer sees it once playback reaches that point. The
choice applies to everyone watching the job. An episode that has already ended is ignored. When the chosen episode
ends, the focus moves to the lowest-numbered episode still running.

## Job states

```
queued ──claim──▶ starting ──started event──▶ running ──result──▶ succeeded | cancelled
  │                  │                           │
  │                  ├─ start timeout ─────────▶ failed
  │                  ├─ result but no started event (event lost) ─▶ failed
  │                  └─ actor died / lease lost ─▶ queued (attempts left) | failed
  ├─ waited > SIM_QUEUE_EXPIRY_S ─▶ expired      ├─ time limit ─▶ failed
  └─ cancel ─▶ cancelled                         └─ actor died / lease lost ─▶ queued | failed
```

| State | Meaning |
|---|---|
| `queued` | Waiting for a dispatcher. |
| `starting` | Claimed by a dispatcher; the actor is being placed, loaded, or is building the environment. |
| `running` | The actor published its `started` event: the simulation began and frames are flowing. |
| `succeeded` | All episodes finished; `result` holds the result message. |
| `failed` | See `error`: start timeout, time limit, started event lost, job raised, or out of attempts. |
| `cancelled` | Cancelled by the user (queued: at once; running: the actor stops within 0.2 s). |
| `expired` | Waited in the queue longer than `SIM_QUEUE_EXPIRY_S`. |

**Started event rule.** A job moves to `running` only when the dispatcher receives the actor's `started` event on
the Valkey channel `jobs:events`. If the actor returns its result and no started event arrived for that attempt
(after waiting `SIM_EVENT_GRACE_S`), the event is treated as lost and the job is `failed`.

**Attempts.** `attempts` counts claims. A crash (the actor process died, or the owning dispatcher stopped renewing the
lease for `SIM_LEASE_S`) sends the job back to `queued` while `attempts < SIM_MAX_ATTEMPTS` (default 3: one try and
two retries), otherwise `failed`. A crash after a cancel request ends `cancelled`. A clean dispatcher shutdown hands
its jobs back without using up an attempt. An exception raised by the job itself is not retried.

## Messages on the WebSocket (`WS /jobs/{id}/stream`) and the Valkey channel `job:{id}`

All JSON. Runner messages carry `attempt`; a retried job starts again with a new `start` message.

| `type` | When | Fields |
|---|---|---|
| `start` | once per attempt | `job_id, layout, team_size, episodes, seed, max_steps, dt, frame_every, policy, playback_delay_s, geometry {arena, couch, agent_radius, walls}, goals, focus, frame, attempt` |
| `frame` | every step | `job_id, seq, t, focus, frame [couch x, y, θ, then x, y, θ per robot], episodes_done, successes, attempt`; every 10th also `status [{episode, state, dist}]` |
| `result` | last, from the actor | `status (succeeded/cancelled), successes, failures, unfinished, success_rate, ci95, mean_time_to_goal_s, mean_final_dist_failed_m, steps, wall_time_s, batch_steps_per_s, policy, seed, attempt` |
| `end` | last, when the job ended without an actor result | `job_id, status, error` |
| `requeued` | after a crash, before the retry | `job_id, attempt, error` |

The server pings every viewer every 15 s and drops one that does not answer within 20 s.

The stream closes after `result` or `end`. A viewer that connects late gets the stored `start` message and, if the
job has ended, the stored terminal message (Valkey first, PostgreSQL once the key has expired).

## Valkey keys

| Key | Written by | Holds | Expires |
|---|---|---|---|
| `job:{id}:start` | actor | the latest attempt's start message | `SIM_KEY_TTL_S` |
| `job:{id}:result` | actor (result), dispatcher or API (end) | the terminal message, stored before it is published | `SIM_KEY_TTL_S` |
| `job:{id}:progress` | actor | `{episodes_done, successes, t}`, every 10th frame | `SIM_KEY_TTL_S` |
| `job:{id}:focus` | API | the episode a viewer asked for; cleared when an attempt starts | `SIM_KEY_TTL_S` |
| `job:{id}:cancel` | API, dispatcher | set when the user cancels a running job | `SIM_KEY_TTL_S` |

## Replays

`{id}.msgpack.zst`: every message of the job (start, frames, result) as consecutive msgpack
objects, zstd-compressed. An attempt writes to `$SIM_DATA_DIR/replays/{id}.a{attempt}.partial`. Only when the job
succeeds is it stored where `SIM_REPLAY_STORE` says: in the same folder (empty, the default) or in S3
(`s3://bucket/folder`). `replay_path` of the job holds the place. If storing fails, the job still succeeds and
`replay_path` stays empty. Partial files of crashed, cancelled or failed attempts are deleted. Read with `service.dispatcher.executor.read_replay`.
