// Load test of the whole service. Each virtual user submits a small job, watches its live stream and waits for the
// result, then starts again.
//
//   k6 run -e MODE=smoke loadtest/smoke_and_load.js     1 user, 3 jobs (default)
//   k6 run -e MODE=load  loadtest/smoke_and_load.js     1 to 20 users over 10 minutes
//
// Optional: -e BASE_URL=http://localhost  -e USERS=20  -e DURATION=10m
import http from 'k6/http';
import exec from 'k6/execution';
import { WebSocket } from 'k6/websockets';
import { Counter, Rate, Trend } from 'k6/metrics';

const BASE = __ENV.BASE_URL || 'http://localhost';
const MODE = __ENV.MODE || 'smoke';
const USERS = Number(__ENV.USERS || 20);
const DURATION = __ENV.DURATION || '10m';
const LAYOUTS = [1, 3, 4];                                    // 2 and 5 run twice as long (1,000 steps)
const JOB_TIMEOUT_MS = 170000;                                // give up on a job after this long

const firstFrame = new Trend('time_to_first_frame', true);    // submit -> first message, what a user waits
const jobTime = new Trend('job_time', true);                  // submit -> result
const succeeded = new Rate('jobs_succeeded');
const frames = new Counter('frames_received');

const scenarios = {
  smoke: { executor: 'shared-iterations', vus: 1, iterations: 3, maxDuration: '10m' },
  load: {
    executor: 'ramping-vus',
    startVUs: 1,
    stages: [{ duration: DURATION, target: USERS }],
    gracefulStop: '3m',                                       // let the last jobs finish and count them
    gracefulRampDown: '3m',
  },
};
if (!scenarios[MODE]) throw new Error(`MODE must be smoke or load, not ${MODE}`);

export const options = {
  scenarios: { [MODE]: scenarios[MODE] },
  summaryTrendStats: ['avg', 'med', 'p(95)', 'max', 'count'],
  thresholds: {
    http_req_failed: ['rate<0.01'],
    jobs_succeeded: ['rate==1'],
    // With 20 users and 4 simulations at once, most of the wait under load is the queue.
    time_to_first_frame: [MODE === 'smoke' ? 'p(95)<5000' : 'p(95)<60000'],
  },
};

// Follows a job's live stream. Resolves with its final status.
function watch(id, submitted) {
  return new Promise((resolve) => {
    const ws = new WebSocket(`${BASE.replace(/^http/, 'ws')}/api/jobs/${id}/stream`);
    let started = false;
    let status = null;
    const timer = setTimeout(() => { status = status || 'timed out'; ws.close(); }, JOB_TIMEOUT_MS);
    const done = (s) => { clearTimeout(timer); resolve(s); };
    ws.onmessage = (event) => {
      const msg = JSON.parse(event.data);
      if (msg.type === 'start' && !started) {
        started = true;
        firstFrame.add(Date.now() - submitted);
      } else if (msg.type === 'frame') {
        frames.add(1);
      } else if (msg.type === 'result' || msg.type === 'end') {
        status = msg.status;
        ws.close();
      }
    };
    ws.onerror = (e) => { status = status || `stream error: ${e.error}`; };
    ws.onclose = () => done(status || 'stream closed early');
  });
}

export default async function () {
  const i = exec.scenario.iterationInTest;
  const job = {
    layout: LAYOUTS[i % 3],
    team_size: 2 + (Math.floor(i / 3) % 3),                   // 2, 3 or 4 robots
    episodes: 5,
  };
  const submitted = Date.now();
  const res = http.post(`${BASE}/api/jobs`, JSON.stringify(job), { headers: { 'Content-Type': 'application/json' } });
  if (res.status !== 201) {
    succeeded.add(false);
    console.error(`submit: HTTP ${res.status} ${res.error || res.body}`);
    await new Promise((r) => setTimeout(r, 5000));            // do not hammer a service that says no
    return;
  }
  const { id } = res.json();
  const status = await watch(id, submitted);
  succeeded.add(status === 'succeeded');
  if (status === 'succeeded') jobTime.add(Date.now() - submitted);
  else console.error(`job ${id}: ${status}`);
}
