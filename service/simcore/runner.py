"""SimulationRunner: run one job as a single batched VMAS environment and yield JSON-ready messages.

Built from the episode logic in scripts/demo3d/record_episodes.py, but streaming: instead of keeping every frame of
every episode, it yields the focus episode's poses step by step, plus job progress, then a final result.

    runner = SimulationRunner(JobRequest(layout=4, team_size=8, episodes=10), load_serving_policy())
    for msg in runner.run():          # start, frame, frame, ..., result
        send(msg)
    runner.result                     # the final result, also the last message
"""
import secrets
import time
from typing import Callable, Dict, Generator, List, Optional

import torch

from .config import LIMITS, SETTINGS, Limits, SimSettings, playback_delay_s
from .messages import JobRequest, r3, wilson_ci
from .policy import ServingPolicy

RUNNING, SUCCESS, FAILED = "running", "success", "failed"


class SimulationRunner:
    def __init__(self, request: JobRequest, policy: ServingPolicy, job_id: str = "local",
                 settings: SimSettings = SETTINGS, limits: Limits = LIMITS,
                 should_stop: Optional[Callable[[], bool]] = None,
                 pick_focus: Optional[Callable[[], Optional[int]]] = None):
        self.req = request
        self.policy = policy
        self.job_id = job_id
        self.settings = settings
        self.limits = limits
        self.should_stop = should_stop or (lambda: False)
        self.pick_focus = pick_focus or (lambda: None)   # the episode a viewer asked for, if any
        self.seed = request.seed if request.seed is not None else secrets.randbelow(2**31 - 1)
        self.focus = 0
        self.result: Optional[Dict] = None

    # ------------------------------------------------------------------ env
    def _make_env(self):
        from src.env.wrappers import LONG_ROUTE_MAX_STEPS, make_couch_env, resolve_max_steps

        s = self.settings
        self.max_steps = resolve_max_steps(s.base_max_steps, self.req.layout, LONG_ROUTE_MAX_STEPS)
        return make_couch_env(
            num_envs=self.req.episodes, n_agents=self.req.team_size, layout_level=self.req.layout, seed=self.seed,
            max_steps=self.max_steps, obs_mode="structured", success_pos_tol=s.pos_tol, success_rot_tol=s.rot_tol,
            couch_mass=s.couch_mass, noise_sigma=s.noise_sigma, **s.env_kwargs, **self.policy.env_kwargs)

    def _pose(self, sc, k: int) -> List[float]:
        """[couch x, y, th, then x, y, th per robot] for episode k."""
        c = sc.couch.state
        out = [c.pos[k, 0], c.pos[k, 1], c.rot.reshape(-1)[k]]
        for ag in sc.world.agents:
            out += [ag.state.pos[k, 0], ag.state.pos[k, 1], ag.state.rot.reshape(-1)[k]]
        return r3(out)

    def _start_message(self, sc) -> Dict:
        lc = sc.layout_config
        goals = torch.cat([sc.goal.state.pos, sc.target_rot.reshape(-1, 1)], -1)
        return {
            "type": "start", "job_id": self.job_id, "layout": self.req.layout, "team_size": self.req.team_size,
            "episodes": self.req.episodes, "seed": self.seed, "max_steps": self.max_steps, "dt": self.settings.dt,
            "frame_every": self.limits.frame_every, "policy": self.policy.fingerprint,
            "playback_delay_s": playback_delay_s(self.req.layout, self.req.team_size, self.max_steps),
            "geometry": {"arena": [float(lc.arena_width), float(lc.arena_length)],
                         "couch": [float(lc.couch_length), float(lc.couch_width)],
                         "agent_radius": float(sc.world.agents[0].shape.radius),
                         "walls": [[float(v) for v in w] for w in sc._wall_boxes()]},
            "goals": [r3(g) for g in goals],
            "focus": self.focus, "frame": self._pose(sc, self.focus),
        }

    # ------------------------------------------------------------------ run
    @torch.no_grad()
    def run(self) -> Generator[Dict, None, Dict]:
        t0 = time.perf_counter()
        B = self.req.episodes
        env = self._make_env()
        sc = env.scenario
        if hasattr(self.policy.act, "reset"):
            self.policy.act.reset()
        obs = env.reset()
        yield self._start_message(sc)

        done = torch.zeros(B, dtype=torch.bool)
        succ = torch.zeros(B, dtype=torch.bool)
        end = torch.full((B,), self.max_steps)
        dist = torch.zeros(B)
        seq, steps, cancelled = 0, 0, False
        for t in range(self.max_steps):
            if self.should_stop():
                cancelled = True
                break
            wanted = self.pick_focus()
            if wanted is not None and 0 <= wanted < B and not done[wanted]:   # an ended episode has nothing to show
                self.focus = wanted
            obs, _, dones, infos = env.step(self.policy.act(obs, env))
            steps = t + 1
            info = infos[0]
            live = ~done
            succ |= live & info["success"]
            dist = torch.where(live, info["dist_to_goal"], dist)
            newly = live & dones
            end = torch.where(newly, torch.full_like(end, steps), end)
            done |= dones

            focus_ended = bool(newly[self.focus])
            if steps % self.limits.frame_every == 0 or focus_ended or done.all():
                seq += 1
                msg = {"type": "frame", "job_id": self.job_id, "seq": seq, "t": round(steps * self.settings.dt, 3),
                       "focus": self.focus, "frame": self._pose(sc, self.focus),
                       "episodes_done": int(done.sum()), "successes": int(succ.sum())}
                if seq % self.limits.status_every == 0 or done.all():
                    msg["status"] = self._status(done, succ, dist)
                yield msg
            if focus_ended and not done.all():
                self.focus = int((~done).nonzero()[0])
            if done.all():
                break

        wall = time.perf_counter() - t0
        self.result = self._result(done, succ, end, dist, steps, wall, cancelled)
        yield self.result
        return self.result

    def _status(self, done, succ, dist) -> List[Dict]:
        out = []
        for k in range(len(done)):
            state = SUCCESS if succ[k] else (FAILED if done[k] else RUNNING)
            out.append({"episode": k, "state": state, "dist": round(float(dist[k]), 3)})
        return out

    def _result(self, done, succ, end, dist, steps, wall, cancelled) -> Dict:
        B = self.req.episodes
        n_succ = int(succ.sum())
        finished = int(done.sum())
        t_succ = end[succ].float() * self.settings.dt
        failed = done & ~succ
        return {
            "type": "result", "job_id": self.job_id, "status": "cancelled" if cancelled else "succeeded",
            "layout": self.req.layout, "team_size": self.req.team_size, "episodes": B, "seed": self.seed,
            "policy": self.policy.fingerprint,
            "successes": n_succ, "failures": int(failed.sum()), "unfinished": B - finished,
            "success_rate": round(n_succ / B, 4), "ci95": list(wilson_ci(n_succ, B)),
            "mean_time_to_goal_s": round(float(t_succ.mean()), 2) if n_succ else None,
            "mean_final_dist_failed_m": round(float(dist[failed].mean()), 3) if failed.any() else None,
            "steps": steps, "wall_time_s": round(wall, 3),
            "batch_steps_per_s": round(steps / wall, 1) if wall > 0 else None,
        }
