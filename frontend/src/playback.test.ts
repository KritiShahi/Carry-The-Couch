import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Playback } from './playback.ts';
import type { EpisodeState, FrameMessage, ResultMessage, StartMessage } from './types.ts';

const start = (attempt = 1, delay = 2): StartMessage => ({
  type: 'start', attempt, team_size: 1, episodes: 2, max_steps: 500, dt: 0.05, playback_delay_s: delay,
  geometry: { arena: [6, 6], couch: [1.2, 0.6], agent_radius: 0.2, walls: [] },
  goals: [[1, 0, 0], [2, 0, 0]], focus: 0, frame: [0, 0, 0, 0, 0, 0],
});
const frame = (seq: number, over: Partial<FrameMessage> = {}): FrameMessage => ({
  type: 'frame', attempt: 1, seq, t: seq * 0.05, focus: 0, frame: [seq, 0, 0, seq, 0, 0], episodes_done: 0,
  successes: 0, ...over,
});
const result = (status: ResultMessage['status'] = 'succeeded'): ResultMessage => ({
  type: 'result', status, episodes: 2, successes: 2, success_rate: 1, ci95: [0.3, 1], mean_time_to_goal_s: 5,
  mean_final_dist_failed_m: null,
});
/** Tick 60 times a second from `from` to `to`. */
const play = (p: Playback, from: number, to: number) => {
  for (let i = 0; i <= Math.round((to - from) * 60); i++) p.tick(from + i / 60);
};
const close = (a: number, b: number, tol = 0.03) => assert.ok(Math.abs(a - b) <= tol, `${a} is not close to ${b}`);

test('waits for the delay, then plays at real time', () => {
  const p = new Playback();
  p.push(start(), 0);
  p.tick(0);
  assert.equal(p.phase, 'waiting');
  for (let i = 1; i <= 100; i++) p.push(frame(i), 0);     // 5 s of simulation
  p.tick(1);
  assert.equal(p.phase, 'buffering');
  assert.equal(p.startsIn(1), 1);
  play(p, 1, 4);
  assert.equal(p.phase, 'playing');
  assert.equal(p.startsIn(4), null);
  close(p.t, 0.05 + 2);                                   // started at 2 s, shown for 2 s
});

test('runs dry, waits for a second of frames, then goes on', () => {
  const p = new Playback();
  p.push(start(1, 0), 0);
  for (let i = 1; i <= 20; i++) p.push(frame(i), 0);
  play(p, 0, 2);
  assert.equal(p.phase, 'buffering');
  close(p.t, 1);
  for (let i = 21; i <= 30; i++) p.push(frame(i), 2);
  play(p, 2, 3);
  assert.equal(p.phase, 'buffering');
  close(p.t, 1);
  for (let i = 31; i <= 80; i++) p.push(frame(i), 3);
  play(p, 3, 4);
  assert.equal(p.phase, 'playing');
  close(p.t, 2);
});

test('plays to the last frame after the result arrives', () => {
  const p = new Playback();
  p.push(start(1, 14), 0);
  for (let i = 1; i <= 40; i++) p.push(frame(i), 0);
  p.push(result(), 0.1);
  play(p, 0.1, 1);
  assert.equal(p.phase, 'playing');                       // everything is here, so no need to wait 14 s
  play(p, 1, 3);
  assert.equal(p.phase, 'finished');
  assert.equal(p.current?.seq, 40);
});

test('a result without frames finishes at once (the job ended before the viewer came)', () => {
  const p = new Playback();
  p.push(start(), 0);
  p.push(result(), 0);
  p.tick(0);
  assert.equal(p.phase, 'finished');
  assert.deepEqual(p.view()?.pose, start().frame);
});

test('cancelling stops where playback is', () => {
  const p = new Playback();
  p.push(start(1, 0), 0);
  for (let i = 1; i <= 100; i++) p.push(frame(i), 0);
  play(p, 0, 1);
  p.push(result('cancelled'), 1);
  play(p, 1, 2);
  assert.equal(p.phase, 'finished');
  close(p.t, 1.05);
});

test('a retried job starts again from its first frame', () => {
  const p = new Playback();
  p.push(start(1, 0), 0);
  for (let i = 1; i <= 50; i++) p.push(frame(i), 0);
  play(p, 0, 1);
  p.push({ type: 'requeued', error: 'actor died' }, 1);
  p.push(frame(51), 1);                                   // a late frame of the interrupted run
  p.tick(1);
  assert.equal(p.phase, 'waiting');
  assert.equal(p.restarting, true);
  assert.equal(p.frames.length, 0);
  p.push(start(2, 0), 5);
  p.push(frame(1, { attempt: 2 }), 5);
  p.tick(5);
  assert.equal(p.restarting, false);
  assert.equal(p.current?.attempt, 2);
  close(p.t, 0.05, 0);
});

test('a job handed back by a clean shutdown reruns under the same attempt', () => {
  const p = new Playback();
  p.push(start(), 0);
  for (let i = 1; i <= 50; i++) p.push(frame(i), 0);
  const run = p.run;
  p.push(start(), 9);                                     // the "requeued" message was missed while disconnected
  p.push(frame(1), 9);
  assert.equal(p.frames.length, 1);
  assert.equal(p.run, run + 1);
});

test('the start message sent twice changes nothing', () => {
  const p = new Playback();
  p.push(start(), 0);
  p.push(frame(1), 0);
  const run = p.run;
  p.push(start(), 0);
  assert.equal(p.run, run);
  assert.equal(p.frames.length, 1);
});

test('a viewer who joins partway starts from the first frame received', () => {
  const p = new Playback();
  p.push(start(1, 0), 0);
  for (let i = 200; i <= 240; i++) p.push(frame(i), 0);
  play(p, 0, 1);
  close(p.t, 11);
});

test('a hidden tab goes on from the same place', () => {
  const p = new Playback();
  p.push(start(1, 0), 0);
  for (let i = 1; i <= 200; i++) p.push(frame(i), 0);
  play(p, 0, 1);
  p.tick(60);
  assert.equal(p.phase, 'playing');
  close(p.t, 1.3);
});

test('blends between frames, but never between two episodes', () => {
  const p = new Playback();
  p.push(start(1, 0), 0);
  p.push(frame(1, { frame: [0, 0, 3.1, 0, 0, 0] }), 0);
  p.push(frame(2, { frame: [1, 0, -3.1, 1, 0, 0] }), 0);
  p.push(frame(3, { focus: 1, frame: [5, 5, 0, 5, 5, 0] }), 0);
  p.tick(0);                                              // starts playing
  p.tick(0.025);                                          // halfway between frames 1 and 2
  const v = p.view()!;
  close(v.pose[0], 0.5, 1e-6);
  close(Math.abs(v.pose[2]), Math.PI, 1e-6);              // the short way round, through 180 degrees
  p.tick(0.06);                                           // after frame 2, before the switch
  assert.deepEqual(p.view()!.pose, [1, 0, -3.1, 1, 0, 0]);
  p.tick(0.2);
  assert.equal(p.view()!.focus, 1);
  assert.deepEqual(p.view()!.trail, { from: 2, to: 2 });  // the trail belongs to the new episode only
});

test('robots face the way they travel', () => {
  const p = new Playback();
  p.push(start(1, 0), 0);
  for (let i = 1; i <= 10; i++) p.push(frame(i, { frame: [0, 0, 0, 0, i * 0.1, 0] }), 0);
  close(p.view()!.headings[0], Math.PI / 2, 1e-6);        // known from the very first frame
});

const status = (...states: EpisodeState[]) => ({ status: states.map((state, episode) => ({ episode, state, dist: 1 })) });

test('tiles show the episodes at the moment being played, not the newest frame', () => {
  const p = new Playback();
  assert.deepEqual(p.tiles(), []);
  p.push(start(1, 0), 0);
  assert.deepEqual(p.tiles(), ['running', 'running']);
  for (let i = 1; i <= 40; i++) p.push(frame(i, i === 30 ? status('success', 'running') : i === 40 ? status('success', 'failed') : {}), 0);
  play(p, 0, 1);                                          // about frame 20
  assert.deepEqual(p.tiles(), ['running', 'running']);
  play(p, 1, 1.6);                                        // past frame 30
  assert.deepEqual(p.tiles(), ['success', 'running']);
  play(p, 1.6, 3);
  assert.deepEqual(p.tiles(), ['success', 'failed']);
});

test('an episode can be picked until the simulation has ended it, even if playback is behind', () => {
  const p = new Playback();
  assert.equal(p.canPick(0), false);
  p.push(start(1, 5), 0);
  assert.equal(p.canPick(1), true);
  p.push(frame(1), 0);
  p.push(frame(2, status('running', 'failed')), 0);
  assert.deepEqual([p.canPick(0), p.canPick(1), p.canPick(2)], [true, false, false]);
  p.push(result(), 0);
  assert.equal(p.canPick(0), false);
});

test('a picked episode is pending until playback reaches it', () => {
  const p = new Playback();
  p.push(start(1, 0), 0);
  for (let i = 1; i <= 20; i++) p.push(frame(i), 0);
  play(p, 0, 0.5);
  p.pick(1);
  assert.equal(p.pending, 1);
  for (let i = 21; i <= 60; i++) p.push(frame(i, { focus: 1 }), 0.5);
  play(p, 0.5, 0.8);
  assert.equal(p.pending, 1);                             // received, not shown yet
  play(p, 0.8, 1.3);
  assert.equal(p.view()!.focus, 1);
  assert.equal(p.pending, null);
});

test('a picked episode that ends before it is streamed is given up', () => {
  const p = new Playback();
  p.push(start(1, 0), 0);
  p.push(frame(1), 0);
  p.pick(1);
  p.push(frame(2, status('running', 'success')), 0);
  assert.equal(p.pending, null);
  p.pick(0);
  p.pick(null);                                           // the server said no
  assert.equal(p.pending, null);
});
