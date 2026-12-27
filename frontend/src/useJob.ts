import { useEffect, useState } from 'react';
import { getJob } from './api';
import { isFinished, type Job } from './types';

const POLL_MS = 500;

/** Follow one job by polling its status until it finishes. `problem` is set while the API cannot be reached. */
export function useJob(initial: Job | null) {
  // What polling last found, and for which job, so nothing of the previous job is shown after a switch.
  const [latest, setLatest] = useState<{ of: Job | null; job: Job | null; problem: string | null }>(
    { of: null, job: null, problem: null });

  useEffect(() => {
    if (!initial || isFinished(initial.status)) return;

    const abort = new AbortController();
    let timer: number | undefined;
    const poll = async () => {
      let finished = false;
      try {
        const next = await getJob(initial.id, abort.signal);
        if (abort.signal.aborted) return;
        setLatest({ of: initial, job: next, problem: null });
        finished = isFinished(next.status);
      } catch (e) {
        if (abort.signal.aborted) return;
        const problem = e instanceof Error ? e.message : String(e);
        setLatest((l) => ({ of: initial, job: l.of === initial ? l.job : initial, problem }));
      }
      if (!finished) timer = window.setTimeout(poll, POLL_MS);   // keep trying through short outages
    };
    void poll();
    return () => {
      abort.abort();
      window.clearTimeout(timer);
    };
  }, [initial]);

  return latest.of === initial ? { job: latest.job, problem: latest.problem } : { job: initial, problem: null };
}
