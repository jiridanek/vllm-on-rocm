# Client retry policy and stream-idle timeout

**Status:** untested · **Priority:** P2 · **Lever:** DSH profile (client)

**Evidence:** `../docs/dsh-pi-ai-notes.md`; the 84-min review (97/637 aborts); session 969e2428 turn 32

## Hypothesis

DSH has `retryPolicy.maxRetries: 50` and pi-ai's 300 s stream-idle timeout. Under a storm, aborted waits are retried and add load. Capping retries, adding jitter, or a smarter backoff could cut the retry wave; session 969e2428 shows 1.6 s and 4.1 s retry delays after ECONNRESET/EPIPE.

## Experiment

1. Reduce `retryPolicy.maxRetries` (50 -> e.g. 5-10) and check the retry delay policy/jitter in the DSH profile.
2. Replay the same model/load; count aborts and retry requests (admission_rejections_total, request_success, log lines).
3. Compare time-to-success for sessions that would have recovered.

## Pass criteria

- fewer in-flight retries during a storm with the same success rate
- no session lost that would have succeeded on a later retry

## Notes

- The 300 s idle timeout and 50 retries are DSH/pi-ai config, not the vLLM repo; changing the profile affects all DSH sessions on this host.
- A client-side mitigation only - it does not shorten the queue.
