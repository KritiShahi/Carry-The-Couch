import { useEffect, useState } from 'react';
import { getJob } from './api';
import { isFinished, type Job } from './types';

const POLL_MS = 500;

/** Follow one job by polling its status until it finishes. `problem` is set while the API cannot be reached. */
export function useJob(initial: Job | null) {
  const [job, setJob] = useState<Job | null>(initial);
  const [problem, setProblem] = useState<string | null>(null);

  useEffect(() => {
    setJob(initial);
    setProblem(null);
    if (!initial || isFinished(initial.status)) return;

    const abort = new AbortController();
    let timer: number | undefined;
    const poll = async () => {
      let finished = false;
      try {
        const next = await getJob(initial.id, abort.signal);
        if (abort.signal.aborted) return;
        setJob(next);
        setProblem(null);
        finished = isFinished(next.status);
      } catch (e) {
        if (abort.signal.aborted) return;
        setProblem(e instanceof Error ? e.message : String(e));
      }
      if (!finished) timer = window.setTimeout(poll, POLL_MS);   // keep trying through short outages
    };
    void poll();
    return () => {
      abort.abort();
      window.clearTimeout(timer);
    };
  }, [initial]);

  return { job, problem };
}
