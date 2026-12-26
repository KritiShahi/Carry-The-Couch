import { STATUS_LABEL, type Job } from './types';

function detail(job: Job): string {
  if (job.status === 'queued' && job.queue_position) return `Number ${job.queue_position} in the queue`;
  if (job.status === 'succeeded' && job.result) return `${job.result.successes} of ${job.episodes} reached the goal`;
  return STATUS_LABEL[job.status];
}

const time = (iso: string) => new Date(iso).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

/** The latest jobs, newest first. Clicking one opens it. */
export function JobList({ jobs, problem, openId, onOpen }: {
  jobs: Job[] | null; problem: boolean; openId: string | undefined; onOpen: (job: Job) => void;
}) {
  return (
    <section className="card" aria-label="Latest simulations">
      <h2>Latest simulations</h2>
      {problem && <p className="problem">The list could not be updated. Still trying…</p>}
      {jobs === null ? !problem && <p className="hint">Loading…</p>
        : jobs.length === 0 ? <p className="hint">Nothing has been run yet.</p>
        : (
          <ul className="jobs">
            {jobs.map((job) => (
              <li key={job.id}>
                <button type="button" aria-pressed={job.id === openId} onClick={() => onOpen(job)}>
                  <span>L{job.layout}, {job.team_size} robots, {job.episodes} ep.</span>
                  <time dateTime={job.created_at}>{time(job.created_at)}</time>
                  <small className={`state ${job.status}`}>{detail(job)}</small>
                </button>
              </li>
            ))}
          </ul>
        )}
    </section>
  );
}
