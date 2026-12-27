// Turns the live message stream into smooth playback. No browser code here, so Node can test it directly.
//
// The simulation can run slower than real time, so frames are collected for `playback_delay_s` (sent by the server)
// before playing at real time. If playback still catches up, it waits for more frames and then goes on.
import type { EndMessage, EpisodeState, FrameMessage, Pose, ResultMessage, StartMessage, StreamMessage } from './types';

const REBUFFER_S = 1;       // after running dry, collect this much before going on
const MAX_TICK_S = 0.25;    // a hidden tab stops ticking; go on from the same place instead of jumping ahead
const HEADING_SPAN = 4;     // frames (0.2 s) over which a robot's direction of travel is measured
const HEADING_MIN_M = 0.006;
const HEADING_SMOOTH = 0.2;

export type Phase = 'waiting' | 'buffering' | 'playing' | 'finished';

export interface View {
  pose: Pose;
  headings: ArrayLike<number>;
  focus: number;
  /** Range of frames shown so far for this episode: the couch's trail. Empty (to < from) before the first frame. */
  trail: { from: number; to: number };
}

export const wrapAngle = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));

export class Playback {
  start: StartMessage | null = null;
  frames: FrameMessage[] = [];
  last: ResultMessage | EndMessage | null = null;
  phase: Phase = 'waiting';
  restarting = false;       // the job was interrupted and is waiting to run again
  run = 0;                  // goes up whenever a run starts from the beginning: redraw everything
  t = 0;                    // simulated seconds shown

  private index = 0;
  private segment: number[] = [];            // per frame: first frame of the same episode's stretch
  private headings: Float32Array[] = [];
  private statusAt: number[] = [];           // per frame: the latest frame up to it that carries the episodes' status
  private wanted: { episode: number; arrives: number | null } | null = null;   // arrives: its first frame
  private playAt: number | null = null;      // first start of playback; null once it has played
  private lastTick: number | null = null;

  /** `now` is any clock in seconds, the same one for push and tick. */
  push(msg: StreamMessage, now: number) {
    switch (msg.type) {
      case 'start':
        if (this.start?.attempt === msg.attempt) return;   // sent again, for example after reconnecting
        this.reset(msg);
        break;
      case 'frame': {
        // Without a start message these are the last frames of an interrupted run.
        if (!this.start || msg.attempt !== this.start.attempt) return;
        const prev = this.frames.at(-1);
        // Numbering starts again when a job handed back by a clean shutdown reruns under the same attempt.
        if (prev && msg.seq <= prev.seq) this.reset(this.start);
        this.append(msg);
        if (this.frames.length === 1) {
          this.t = msg.t;                                  // not 0 for a viewer who joined partway
          this.playAt = now + this.start!.playback_delay_s;
        }
        break;
      }
      case 'requeued':
        this.reset(null);
        this.restarting = true;
        break;
      default:
        this.last = msg;
    }
  }

  tick(now: number) {
    const dt = Math.min(Math.max(now - (this.lastTick ?? now), 0), MAX_TICK_S);
    this.lastTick = now;
    if (this.phase === 'finished') return;
    if (this.last && this.last.status !== 'succeeded') {   // cancelled or failed: stop where it is
      this.phase = 'finished';
      return;
    }
    const end = this.frames.at(-1)?.t;
    if (end === undefined) {
      this.phase = this.last ? 'finished' : 'waiting';
      return;
    }
    if (this.phase !== 'playing') {
      const ready = this.last !== null || (this.playAt !== null ? now >= this.playAt : end - this.t >= REBUFFER_S);
      this.phase = ready ? 'playing' : 'buffering';
      if (ready) this.playAt = null;
      return;
    }
    this.t = Math.min(this.t + dt, end);
    while (this.index + 1 < this.frames.length && this.frames[this.index + 1].t <= this.t) this.index++;
    if (this.t >= end) this.phase = this.last ? 'finished' : 'buffering';
  }

  /** Seconds until playback first starts; null once it has, or while nothing has arrived. */
  startsIn(now: number): number | null {
    return this.playAt === null ? null : Math.max(0, this.playAt - now);
  }

  /** The frame being shown, for its counters. */
  get current(): FrameMessage | null {
    return this.frames[this.index] ?? null;
  }

  view(): View | null {
    if (!this.start) return null;
    const a = this.current;
    if (!a) {
      const { frame, focus, team_size } = this.start;
      return { pose: frame, headings: new Float32Array(team_size), focus, trail: { from: 0, to: -1 } };
    }
    const trail = { from: this.segment[this.index], to: this.index };
    const b = this.frames[this.index + 1];
    const ha = this.headings[this.index];
    if (!b || b.focus !== a.focus) return { pose: a.frame, headings: ha, focus: a.focus, trail };

    const u = Math.min(Math.max((this.t - a.t) / (b.t - a.t), 0), 1);
    const hb = this.headings[this.index + 1];
    const turn = (from: number, to: number) => from + wrapAngle(to - from) * u;
    return {
      pose: a.frame.map((v, i) => (i % 3 === 2 ? turn(v, b.frame[i]) : v + (b.frame[i] - v) * u)),
      headings: ha.map((h, k) => turn(h, hb[k])),
      focus: a.focus,
      trail,
    };
  }

  /** Every episode's state at the moment being shown. Empty when there is nothing to show. */
  tiles(): EpisodeState[] {
    if (!this.start || (this.last && !this.frames.length)) return [];
    return this.states(this.index);
  }

  /** Can the stream still move to this episode? Decided by the newest frame received, not the one being shown. */
  canPick(episode: number): boolean {
    return this.start !== null && this.last === null && this.states(this.frames.length - 1)[episode] === 'running';
  }

  /** The viewer asked for this episode (null: the server said no). */
  pick(episode: number | null) {
    this.wanted = episode === null ? null : { episode, arrives: null };
  }

  /** The episode asked for, until playback reaches it or it ends before it could be streamed. */
  get pending(): number | null {
    if (!this.wanted) return null;
    const { episode, arrives } = this.wanted;
    return (arrives === null ? this.canPick(episode) : this.index < arrives) ? episode : null;
  }

  private states(frame: number): EpisodeState[] {
    const out = new Array<EpisodeState>(this.start!.episodes).fill('running');
    for (const s of this.frames[this.statusAt[frame] ?? -1]?.status ?? []) out[s.episode] = s.state;
    return out;
  }

  private reset(start: StartMessage | null) {
    this.start = start;
    this.frames = [];
    this.segment = [];
    this.headings = [];
    this.statusAt = [];
    this.wanted = null;
    this.last = null;
    this.phase = 'waiting';
    this.restarting = false;
    this.t = 0;
    this.index = 0;
    this.playAt = null;
    this.run++;
  }

  /** Robots are round and slide in any direction, so each is drawn facing the way it travels (as in the demo). */
  private append(msg: FrameMessage) {
    const i = this.frames.length;
    const from = i > 0 && this.frames[i - 1].focus === msg.focus ? this.segment[i - 1] : i;
    this.frames.push(msg);
    this.segment.push(from);
    this.statusAt.push(msg.status ? i : this.statusAt[i - 1] ?? -1);
    if (this.wanted?.arrives === null && msg.focus === this.wanted.episode) this.wanted.arrives = i;
    const known = i > from ? this.headings[i - 1] : null;
    const h = new Float32Array((msg.frame.length - 3) / 3);
    const ref = this.frames[Math.max(from, i - HEADING_SPAN)].frame;
    for (let k = 0; k < h.length; k++) {
      const dx = msg.frame[3 + 3 * k] - ref[3 + 3 * k], dy = msg.frame[4 + 3 * k] - ref[4 + 3 * k];
      h[k] = known ? known[k] : 0;
      if (Math.hypot(dx, dy) <= HEADING_MIN_M) continue;
      const target = Math.atan2(dy, dx);
      if (known && known[k] !== 0) {
        h[k] = known[k] + HEADING_SMOOTH * wrapAngle(target - known[k]);
      } else {                                             // first movement: face that way from the start
        h[k] = target;
        for (let j = from; j < i; j++) this.headings[j][k] = target;
      }
    }
    this.headings.push(h);
  }
}
