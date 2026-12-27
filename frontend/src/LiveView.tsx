import { useEffect, useRef, useState } from 'react';
import { focusEpisode, openStream } from './api';
import { EpisodeTiles } from './EpisodeTiles';
import { Playback, type Phase } from './playback';
import { ResultCard } from './ResultCard';
import { CouchScene, type Camera } from './scene';
import type { EndMessage, EpisodeState, ResultMessage } from './types';

const HUD_EVERY_S = 0.1;    // the scene redraws every frame, the numbers ten times a second
const CAMERAS: { mode: Camera; name: string }[] = [
  { mode: 'angled', name: 'Angled' }, { mode: 'top', name: 'Top' }, { mode: 'follow', name: 'Follow' },
];

interface Hud {
  phase: Phase;
  startsIn: number | null;
  restarting: boolean;
  t: number;
  limit: number;
  episode: number;
  episodes: number;
  distance: number | null;
  successes: number;
  last: ResultMessage | EndMessage | null;
  recorded: boolean;        // false: the job ended before this viewer came, so there are no frames
  tiles: EpisodeState[];
  pickable: boolean[];
  pending: number | null;
  no3d: boolean;            // the browser cannot show the 3D view; the numbers and the result still work
}

function readHud(p: Playback, now: number, no3d: boolean): Hud {
  const view = p.view();
  const goal = view && p.start ? p.start.goals[view.focus] : null;
  const tiles = p.tiles();
  const done = p.phase === 'finished' && p.last?.type === 'result';
  return {
    phase: p.phase,
    startsIn: p.startsIn(now),
    restarting: p.restarting,
    t: p.t,
    limit: p.start ? p.start.max_steps * p.start.dt : 0,
    episode: view ? view.focus + 1 : 0,
    episodes: p.start?.episodes ?? 0,
    distance: view && goal ? Math.hypot(view.pose[0] - goal[0], view.pose[1] - goal[1]) : null,
    successes: done ? (p.last as ResultMessage).successes : p.current?.successes ?? 0,
    last: p.last,
    recorded: p.frames.length > 0,
    tiles,
    pickable: tiles.map((_, k) => p.canPick(k)),
    pending: p.pending,
    no3d,
  };
}

function notice(h: Hud | null, connected: boolean): string | null {
  if (!h || (h.phase === 'waiting' && connected)) {
    return h?.restarting ? 'The run was interrupted. Waiting for it to start again…' : 'Waiting for the simulation to start…';
  }
  if (h.phase === 'finished') {
    if (h.last?.status === 'succeeded') return h.recorded ? null : 'This run has ended. Only its result can be shown.';
    return h.last?.status === 'cancelled' ? 'Simulation cancelled' : 'The simulation ended early';
  }
  if (!connected && !h.last) return 'Connection lost. Reconnecting…';
  if (h.phase === 'buffering') return h.startsIn !== null ? `Playback starts in ${Math.ceil(h.startsIn)} s` : 'Buffering…';
  return null;
}

/** One job, live. Mount it with the job's id as `key`, so each job starts with a fresh view. */
export function LiveView({ jobId }: { jobId: string }) {
  const root = useRef<HTMLElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const scene = useRef<CouchScene | null>(null);
  const player = useRef<Playback | null>(null);
  const [hud, setHud] = useState<Hud | null>(null);
  const [connected, setConnected] = useState(true);
  const [camera, setCamera] = useState<Camera>('angled');

  useEffect(() => {
    const clock = () => performance.now() / 1000;
    const playback = new Playback();
    player.current = playback;
    try {
      scene.current = new CouchScene(canvas.current!);
    } catch {
      scene.current = null;
    }
    const stop = openStream(jobId, (msg) => playback.push(msg, clock()), setConnected);

    let request = 0, shownRun = -1, hudAt = 0;
    const draw = () => {
      request = requestAnimationFrame(draw);
      const now = clock();
      playback.tick(now);
      const view = playback.view(), s = scene.current;
      if (s && view && playback.start) {
        if (playback.run !== shownRun) {
          s.load(playback.start);
          shownRun = playback.run;
        }
        s.show(view, playback.frames);
      }
      s?.render();
      if (now - hudAt >= HUD_EVERY_S) {
        hudAt = now;
        setHud(readHud(playback, now, s === null));
      }
    };
    draw();
    return () => {
      cancelAnimationFrame(request);
      stop();
      scene.current?.dispose();
      scene.current = null;
    };
  }, [jobId]);

  // On a phone the view sits above the form, so bring it into sight when a run starts.
  useEffect(() => {
    if (matchMedia('(max-width: 800px)').matches) root.current?.scrollIntoView({ block: 'start' });
  }, []);

  const pickCamera = (mode: Camera) => {
    setCamera(mode);
    scene.current?.setCamera(mode);
  };
  const pickEpisode = (episode: number) => {
    player.current?.pick(episode);
    focusEpisode(jobId, episode).catch(() => player.current?.pick(null));   // it ended in the meantime
  };
  const text = notice(hud, connected);
  const result = hud?.phase === 'finished' && hud.last?.type === 'result' && hud.last.status === 'succeeded' ? hud.last : null;

  return (
    <section className="view" aria-label="Simulation view" ref={root}>
      <div className="stagewrap">
        <div className="stage">
          <canvas ref={canvas} aria-label="3D view of robots carrying a couch" />
          {hud?.no3d ? <p className="notice">This browser cannot show the 3D view.</p> : text && <p className="notice" role="status">{text}</p>}
        </div>
        {result && <ResultCard result={result} />}
      </div>
      <dl className="hud">
        <div><dt>Time</dt><dd>{hud && hud.limit ? `${hud.t.toFixed(1)} / ${hud.limit.toFixed(0)} s` : '–'}</dd></div>
        <div><dt>Showing episode</dt><dd>{hud?.episode ? `${hud.episode} of ${hud.episodes}` : '–'}</dd></div>
        <div><dt>Distance to goal</dt><dd>{hud && hud.distance !== null ? `${hud.distance.toFixed(2)} m` : '–'}</dd></div>
        <div><dt>Reached the goal</dt><dd>{hud?.episodes ? `${hud.successes} of ${hud.episodes}` : '–'}</dd></div>
      </dl>
      {hud && hud.tiles.length > 0 && (
        <EpisodeTiles states={hud.tiles} showing={hud.episode - 1} pending={hud.pending} pickable={hud.pickable}
          computed={hud.last !== null} onPick={pickEpisode} />
      )}
      <div className="viewbar">
        <div className="seg cams" role="group" aria-label="Camera">
          {CAMERAS.map((c) => (
            <button key={c.mode} type="button" aria-pressed={camera === c.mode} onClick={() => pickCamera(c.mode)}>{c.name}</button>
          ))}
        </div>
        <ul className="legend">
          <li style={{ '--dot': '#35e0c1' } as React.CSSProperties}>Robot</li>
          <li style={{ '--dot': '#ffb547' } as React.CSSProperties}>Robot touching the couch</li>
          <li style={{ '--dot': '#c9824f' } as React.CSSProperties}>Couch</li>
          <li style={{ '--dot': '#3fcf6e' } as React.CSSProperties}>Goal</li>
        </ul>
      </div>
    </section>
  );
}
