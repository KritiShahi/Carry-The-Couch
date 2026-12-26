import { useState } from 'react';
import { cancelJob, getConfig, getJobs, submitJob } from './api';
import { JobForm } from './JobForm';
import { JobList } from './JobList';
import { LiveView } from './LiveView';
import { StatusCard } from './StatusCard';
import type { Job, JobRequest } from './types';
import { useJob } from './useJob';
import { usePolled } from './usePolled';

const LIST_POLL_MS = 3000;
const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

export function App() {
  const [opened, setOpened] = useState<Job | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { job, problem } = useJob(opened);
  const config = usePolled(getConfig, LIST_POLL_MS, true);
  const list = usePolled(getJobs, LIST_POLL_MS);

  const open = (next: Job) => {
    setError(null);
    if (next.id === opened?.id) return;
    setCancelling(false);
    setOpened(next);
  };

  const run = async (req: JobRequest) => {
    setSubmitting(true);
    setError(null);
    try {
      open(await submitJob(req));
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
          {config.value ? <JobForm config={config.value} busy={submitting} onSubmit={run} />
            : <p className="card" role="status">{config.problem ? 'Could not reach the simulation service. Still trying…' : 'Loading…'}</p>}
          {error && <p className="card problem" role="alert">{error}</p>}
          {job && <StatusCard job={job} problem={problem} cancelling={cancelling} onCancel={cancel} />}
          <JobList jobs={list.value} problem={list.problem} openId={opened?.id} onOpen={open} />
        </div>
        {opened ? <LiveView key={opened.id} jobId={opened.id} />
          : <section className="view empty" aria-label="Simulation view">
              <div className="stage"><p className="notice">Run a simulation to watch it here.</p></div>
            </section>}
      </main>
    </>
  );
}
