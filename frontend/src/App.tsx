import { useState } from 'react';
import { cancelJob, submitJob } from './api';
import { JobForm } from './JobForm';
import { LiveView } from './LiveView';
import { StatusCard } from './StatusCard';
import { isFinished, type Job, type JobRequest } from './types';
import { useJob } from './useJob';

const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

export function App() {
  const [submitted, setSubmitted] = useState<Job | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { job, problem } = useJob(submitted);
  const busy = submitting || (job !== null && !isFinished(job.status));

  const run = async (req: JobRequest) => {
    setSubmitting(true);
    setCancelling(false);
    setError(null);
    try {
      setSubmitted(await submitJob(req));
    } catch (e) {
      setError(message(e));
    } finally {
      setSubmitting(false);
    }
  };

  const cancel = async () => {
    if (!job) return;
    setCancelling(true);       // stays on until polling shows the job has stopped
    setError(null);
    try {
      await cancelJob(job.id);
    } catch (e) {
      setCancelling(false);
      setError(message(e));
    }
  };

  return (
    <>
      <header>
        <h1>Carry the Couch <span>Together</span></h1>
        <p>Pick a layout and a team, and watch the robots move the couch.</p>
      </header>
      <main>
        <div className="side">
          <JobForm busy={busy} onSubmit={run} />
          {error && <p className="card problem" role="alert">{error}</p>}
          {job && <StatusCard job={job} problem={problem} cancelling={cancelling} onCancel={cancel} />}
        </div>
        {submitted ? <LiveView key={submitted.id} jobId={submitted.id} />
          : <section className="view empty" aria-label="Simulation view">
              <div className="stage"><p className="notice">Run a simulation to watch it here.</p></div>
            </section>}
      </main>
    </>
  );
}
