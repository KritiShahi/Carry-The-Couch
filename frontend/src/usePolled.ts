import { useEffect, useState } from 'react';

/** Load something now and again `everyMs` after each answer. With `once`, stop after the first answer. The last good
 *  value stays while the server cannot be reached; `problem` says that this is so. `load` must not change. */
export function usePolled<T>(load: (signal: AbortSignal) => Promise<T>, everyMs: number, once = false) {
  const [value, setValue] = useState<T | null>(null);
  const [problem, setProblem] = useState(false);

  useEffect(() => {
    const abort = new AbortController();
    let timer: number | undefined;
    const poll = async () => {
      let ok = false;
      try {
        const next = await load(abort.signal);
        if (abort.signal.aborted) return;
        setValue(next);
        ok = true;
      } catch {
        if (abort.signal.aborted) return;
      }
      setProblem(!ok);
      if (!(once && ok)) timer = window.setTimeout(poll, everyMs);
    };
    void poll();
    return () => {
      abort.abort();
      window.clearTimeout(timer);
    };
  }, [load, everyMs, once]);

  return { value, problem };
}
