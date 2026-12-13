import { isFinished, type Job, type JobStatus } from './types';

const LABEL: Record<JobStatus, string> = {
  queued: 'Waiting in the queue',
  starting: 'Starting',
  running: 'Running',
  succeeded: 'Finished',
  failed: 'Failed',
  cancelled: 'Cancelled',
  expired: 'Expired in the queue',
};
const STEPS = ['queued', 'starting', 'running', 'succeeded'] as const;

export function StatusCard({ job, problem, cancelling, onCancel }: {
  job: Job; problem: string | null; cancelling: boolean; onCancel: () => void;
}) {
  const reached = STEPS.indexOf(job.status as (typeof STEPS)[number]);   // -1: failed, cancelled or expired
  const p = job.progress;
  return (
    <section className="card" aria-label="Simulation status">
      <div className="statushead">
        <strong className={`state ${job.status}`} role="status">{LABEL[job.status]}</strong>
        {!isFinished(job.status) && (
          <button type="button" onClick={onCancel} disabled={cancelling}>{cancelling ? 'Cancelling…' : 'Cancel'}</button>
        )}
      </div>
      {reached >= 0 && (
        <ol className="steps" aria-hidden="true">
          {STEPS.map((s, i) => <li key={s} className={i <= reached ? 'on' : ''}>{s}</li>)}
        </ol>
      )}
      <dl>
        <dt>Setup</dt><dd>L{job.layout}, {job.team_size} robots</dd>
        <dt>Episodes done</dt><dd>{p ? p.episodes_done : 0} of {job.episodes}</dd>
        <dt>Reached the goal</dt><dd>{p ? p.successes : 0}</dd>
        {job.attempts > 1 && <><dt>Attempt</dt><dd>{job.attempts}</dd></>}
      </dl>
      {job.error && <p className={isFinished(job.status) ? 'problem' : 'hint'}>{job.error}</p>}
      {problem && <p className="problem">{problem} Still trying…</p>}
      <p className="hint id">Job {job.id}</p>
    </section>
  );
}
