import type { Config, Job, JobRequest, StreamMessage } from './types';

const BASE = '/api';

export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
  }
}

/** FastAPI sends {detail: "text"} for our own errors and {detail: [{msg}]} for validation errors. */
async function errorMessage(res: Response): Promise<string> {
  const detail = await res.json().then((b) => b?.detail, () => undefined);
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) return detail.map((d) => d.msg).join('; ');
  return res.status >= 500 ? 'The simulation service is not responding. Is the API running on port 8000?'
    : `Request failed (${res.status})`;
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(BASE + path, init);
  } catch (e) {
    if (e instanceof DOMException && e.name === 'AbortError') throw e;
    throw new ApiError('Could not reach the server.', 0);
  }
  if (!res.ok) throw new ApiError(await errorMessage(res), res.status);
  return res.json() as Promise<T>;
}

export const submitJob = (req: JobRequest) =>
  call<Job>('/jobs', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(req) });

export const getJob = (id: string, signal?: AbortSignal) => call<Job>(`/jobs/${id}`, { signal });

export const getJobs = (signal?: AbortSignal) =>
  call<{ jobs: Job[] }>('/jobs?limit=20', { signal }).then((r) => r.jobs);

export const getConfig = (signal?: AbortSignal) => call<Config>('/config', { signal });

/** Ask for another episode (from 0) to be streamed. */
export const focusEpisode = (id: string, episode: number) =>
  call<Job>(`/jobs/${id}/focus`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ episode }) });

export const cancelJob = (id: string) => call<Job>(`/jobs/${id}/cancel`, { method: 'POST' });

const NO_SUCH_JOB = 4404;
const RECONNECT_MS = 1000;

/** Follow a job's live messages, reconnecting if the connection drops before the job ends. Returns a stop function. */
export function openStream(id: string, onMessage: (msg: StreamMessage) => void, onConnected: (ok: boolean) => void) {
  let ws: WebSocket;
  let timer: number | undefined;
  let over = false;
  const connect = () => {
    ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}${BASE}/jobs/${id}/stream`);
    ws.onopen = () => { if (!over) onConnected(true); };
    ws.onmessage = (e) => {
      if (over) return;
      const msg = JSON.parse(e.data) as StreamMessage;
      if (msg.type === 'result' || msg.type === 'end') over = true;   // the server closes after this one
      onMessage(msg);
    };
    ws.onclose = (e) => {
      if (over || e.code === NO_SUCH_JOB) return;
      onConnected(false);
      timer = window.setTimeout(connect, RECONNECT_MS);
    };
  };
  connect();
  return () => {
    over = true;
    window.clearTimeout(timer);
    ws.close();
  };
}
