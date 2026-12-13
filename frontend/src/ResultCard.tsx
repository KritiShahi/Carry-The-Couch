import type { ResultMessage } from './types';

const pct = (v: number) => `${Math.round(v * 100)}%`;

export function ResultCard({ result }: { result: ResultMessage }) {
  const failed = result.episodes - result.successes;
  return (
    <section className="card result" aria-label="Result">
      <div className="big">{pct(result.success_rate)}</div>
      <p>{result.successes} of {result.episodes} episodes reached the goal</p>
      <dl>
        <dt>Likely range (95%)</dt><dd>{pct(result.ci95[0])} to {pct(result.ci95[1])}</dd>
        {result.mean_time_to_goal_s !== null && <><dt>Average time to goal</dt><dd>{result.mean_time_to_goal_s.toFixed(1)} s</dd></>}
        {failed > 0 && result.mean_final_dist_failed_m !== null &&
          <><dt>Misses ended, on average</dt><dd>{result.mean_final_dist_failed_m.toFixed(2)} m away</dd></>}
      </dl>
    </section>
  );
}
