#!/bin/sh
# Stops the pod it runs on, so a finished or forgotten job stops billing even if no one is watching (a laptop that
# sleeps stops any local timer). It stops the pod GRACE_MIN minutes after DONE_FILE appears (time to copy results off),
# or MAX_HOURS after it starts, whichever comes first. Uses the API key and pod id Runpod puts in every pod's
# environment. Start it in the background before the job: nohup pod/watchdog.sh > /dev/null 2>&1 &
MAX_HOURS=${MAX_HOURS:-3.5}
GRACE_MIN=${GRACE_MIN:-45}
DONE_FILE=${DONE_FILE:-/workspace/DONE}
LOG=${LOG:-/workspace/watchdog.log}
API=${RUNPOD_API:-https://api.runpod.io/v2}
max=$(awk "BEGIN {print int($MAX_HOURS * 3600)}")
start=$(date +%s)
echo "$(date -u) watching: stop at done + ${GRACE_MIN}m, or after ${MAX_HOURS}h" >> "$LOG"
while true; do
  now=$(date +%s)
  if [ $((now - start)) -ge "$max" ]; then reason="${MAX_HOURS}h limit"; break; fi
  if [ -f "$DONE_FILE" ] && [ $((now - $(stat -c %Y "$DONE_FILE"))) -ge $((GRACE_MIN * 60)) ]; then
    reason="done ${GRACE_MIN}m ago"; break
  fi
  sleep "${POLL_SECONDS:-60}"
done
echo "$(date -u) stopping: $reason" >> "$LOG"
curl -s -m 30 -X POST -H "Authorization: Bearer $RUNPOD_API_KEY" -H "Content-Type: application/json" \
     -d '{"action":"stop"}' "$API/pods/$RUNPOD_POD_ID/action" >> "$LOG" 2>&1
