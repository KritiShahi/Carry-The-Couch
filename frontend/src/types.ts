// The API contract the page uses (service/contracts.md, service/models.py).

export type JobStatus = 'queued' | 'starting' | 'running' | 'succeeded' | 'failed' | 'cancelled' | 'expired';

export interface JobRequest {
  layout: number;
  team_size: number;
  episodes: number;
}

export interface Job extends JobRequest {
  id: string;
  status: JobStatus;
  seed: number;
  attempts: number;
  cancel_requested: boolean;
  created_at: string;
  error: string | null;
  progress: { episodes_done: number; successes: number; t: number } | null;
  /** 1 = next; null once the job has left the queue. */
  queue_position: number | null;
  result: ResultMessage | null;
}

const TERMINAL: readonly JobStatus[] = ['succeeded', 'failed', 'cancelled', 'expired'];
export const isFinished = (status: JobStatus) => TERMINAL.includes(status);

export const STATUS_LABEL: Record<JobStatus, string> = {
  queued: 'Waiting in the queue',
  starting: 'Starting',
  running: 'Running',
  succeeded: 'Finished',
  failed: 'Failed',
  cancelled: 'Cancelled',
  expired: 'Expired in the queue',
};

export const LAYOUTS = [
  { level: 1, name: 'Open floor' },
  { level: 2, name: 'Wall' },
  { level: 3, name: 'Corridor' },
  { level: 4, name: 'Gate' },
  { level: 5, name: 'L-corner' },
] as const;

/** What a job may ask for (GET /config). */
export interface Config {
  layouts: number[];
  min_team: number;
  max_team: number;
  /** Smallest teams first; each applies to teams up to max_team_size. */
  episode_caps: { max_team_size: number; max_episodes: number }[];
}
export const maxEpisodes = (config: Config, teamSize: number) =>
  config.episode_caps.find((c) => teamSize <= c.max_team_size)?.max_episodes ?? 1;

// ---------------------------------------------------------------- messages on WS /jobs/{id}/stream

/** [couch x, y, angle, then x, y, angle for each robot], in metres and radians. */
export type Pose = number[];

export interface StartMessage {
  type: 'start';
  attempt: number;
  team_size: number;
  episodes: number;
  max_steps: number;
  dt: number;
  playback_delay_s: number;
  /** walls: [centre x, centre y, half width, half height] */
  geometry: { arena: [number, number]; couch: [number, number]; agent_radius: number; walls: number[][] };
  goals: [number, number, number][];
  focus: number;
  frame: Pose;
}

export type EpisodeState = 'running' | 'success' | 'failed';

export interface FrameMessage {
  type: 'frame';
  attempt: number;
  seq: number;
  t: number;
  focus: number;
  frame: Pose;
  episodes_done: number;
  successes: number;
  /** Every episode, on every 10th frame and the last one. */
  status?: { episode: number; state: EpisodeState; dist: number }[];
}

export interface ResultMessage {
  type: 'result';
  status: 'succeeded' | 'cancelled';
  episodes: number;
  successes: number;
  success_rate: number;
  ci95: [number, number];
  mean_time_to_goal_s: number | null;
  mean_final_dist_failed_m: number | null;
}

export interface EndMessage {
  type: 'end';
  status: JobStatus;
  error: string | null;
}

export interface RequeuedMessage {
  type: 'requeued';
  error: string;
}

export type StreamMessage = StartMessage | FrameMessage | ResultMessage | EndMessage | RequeuedMessage;
