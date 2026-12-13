import { useState, type FormEvent } from 'react';
import { LAYOUTS, MAX_TEAM, MIN_TEAM, maxEpisodes, type JobRequest } from './types';

const TEAM_SIZES = Array.from({ length: MAX_TEAM - MIN_TEAM + 1 }, (_, i) => MIN_TEAM + i);

export function JobForm({ busy, onSubmit }: { busy: boolean; onSubmit: (req: JobRequest) => void }) {
  const [layout, setLayout] = useState(4);
  const [team, setTeam] = useState(8);
  const [episodes, setEpisodes] = useState(10);
  const cap = maxEpisodes(team);

  const pickTeam = (n: number) => {
    setTeam(n);
    setEpisodes((e) => Math.min(e, maxEpisodes(n)));
  };
  const submit = (e: FormEvent) => {
    e.preventDefault();
    onSubmit({ layout, team_size: team, episodes });
  };

  return (
    <form className="card" onSubmit={submit}>
      <fieldset disabled={busy}>
        <legend>Layout</legend>
        <div className="seg layouts">
          {LAYOUTS.map((l) => (
            <button key={l.level} type="button" aria-pressed={layout === l.level} onClick={() => setLayout(l.level)}>
              L{l.level}<small>{l.name}</small>
            </button>
          ))}
        </div>
      </fieldset>
      <fieldset disabled={busy}>
        <legend>Robots</legend>
        <div className="seg team">
          {TEAM_SIZES.map((n) => (
            <button key={n} type="button" aria-pressed={team === n} aria-label={`${n} robots`}
              onClick={() => pickTeam(n)}>{n}</button>
          ))}
        </div>
      </fieldset>
      <fieldset disabled={busy}>
        <legend><label htmlFor="episodes">Episodes</label></legend>
        <div className="row">
          <input id="episodes" type="range" min={1} max={cap} value={episodes}
            onChange={(e) => setEpisodes(Number(e.target.value))} />
          <output htmlFor="episodes">{episodes} of {cap}</output>
        </div>
        <p className="hint">Up to {cap} episodes with {team} robots.</p>
      </fieldset>
      <button className="primary" type="submit" disabled={busy}>{busy ? 'Simulation in progress' : 'Run simulation'}</button>
    </form>
  );
}
