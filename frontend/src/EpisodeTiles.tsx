import type { EpisodeState } from './types';

const WORDS: Record<EpisodeState, string> = { running: 'running', success: 'reached the goal', failed: 'failed' };
const MARK: Record<EpisodeState, string> = { running: '', success: '✓', failed: '✕' };

/** One tile per episode, at the moment being shown. Clicking a running one asks the server to stream it. */
export function EpisodeTiles({ states, showing, pending, pickable, computed, onPick }: {
  states: EpisodeState[]; showing: number; pending: number | null; pickable: boolean[]; computed: boolean;
  onPick: (episode: number) => void;
}) {
  const hint = pending !== null ? `Switching to episode ${pending + 1} once playback gets there…`
    : computed ? 'The simulation is already computed, so the episode can no longer be changed.'
    : 'Click a running episode to watch it.';
  return (
    <section className="episodes" aria-label="Episodes">
      <div className="tiles">
        {states.map((state, k) => (
          <button key={k} type="button" className={`tile ${state}${pending === k ? ' pending' : ''}`}
            aria-pressed={showing === k} disabled={!pickable[k] || showing === k} onClick={() => onPick(k)}
            aria-label={`Episode ${k + 1}, ${WORDS[state]}`} title={`Episode ${k + 1}: ${WORDS[state]}`}>
            {k + 1}{MARK[state] && <span aria-hidden="true">{MARK[state]}</span>}
          </button>
        ))}
      </div>
      <p className="hint">{hint}</p>
    </section>
  );
}
