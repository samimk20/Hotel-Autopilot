# Hotel Autopilot — Shared Practice and Final Build

## Files
- `Hotel_Manager_Colab_Final.ipynb`: Google Colab notebook for both practice and final.
- `hotel_manager_final.py`: Python manager source.
- `test_hotel_manager_final.py`: local test suite using simulated data; it does not contact the hotel service.
- `requirements_hotel_manager_final.txt`: Python dependency list.

## Run it
1. Upload the notebook to Google Colab.
2. Start a practice day on the challenge page.
3. Run Cell 1, then Cell 2 immediately.
4. Enter the hotel API key in the hidden prompt. A Groq key is optional.
5. Monitor with Cell 3 (`hm.status()` and `hm.tail(40)`). These show local state/logs and do not submit hotel actions.
6. Do not run Cell 2 a second time during an active hotel day. Cell 4 stops the manager.
7. After practice finishes, check its score. Stop the old manager if it is still running before starting another day.

Use the same notebook for the 30-minute final. Do not change polling intervals, deadlines, or wait timers for the final; every operational decision uses `hotel_time` returned by the hotel API.

## Time calculations
The hotel day is 06:00–22:00 = 960 simulated minutes.

| Rule | Practice (about 12 real minutes) | Final (about 30 real minutes) |
|---|---:|---:|
| 30 hotel minutes | 22.5 real seconds | 56.25 real seconds |
| 45 hotel minutes | 33.75 real seconds | 84.375 real seconds |
| 2 hotel hours / 120 minutes | 90 real seconds | 225 real seconds |
| 4 hotel hours / 240 minutes | 180 real seconds | 450 real seconds |

These conversions are estimates only. The program does not use them as timers. It compares hotel timestamps for the 30-minute guest grace period, 30-minute cleaning duration, 45-minute repair duration, 30-minute urgent reply deadline, 2-hour reply/repair deadlines, and 4-hour cleaning deadline.

## Improvements made after the 72/100 practice
- Explicit room-only notices no longer inherit unsupported floor bans from AI output.
- Rooms promised to upcoming guests remain reserved when an existing guest is moved.
- Existing guests are not moved merely for soft preferences; explicit safety, room-size, step-free and parsed floor-limit requirements are treated as hard requirements.
- Notice rooms are prioritised for cleaning, with a move scheduled 35 hotel minutes before a clean-by deadline (30 minutes to clean plus a 5-minute buffer).
- Room assignment rechecks the live room board and rejects occupied, dirty, cleaner-occupied, undersized or restricted rooms.
- Clear mobility comments (including wheelchair references) require floor 1; ordinal floor comments such as “second floor” are recognised.
- Refund and safety messages are escalated; replies never promise a refund.
- Electrical/fire-risk reports escalate, queue repair and restrict the room so a guest move is attempted if a suitable safe room is available.
- Repair jobs are queued for one repair person at a time. If the completion event is missing, the repair slot is released after the 45-minute job plus a 10-minute buffer.
- Event IDs returned as numeric strings are handled when advancing the event cursor.
- POST requests are not automatically retried after an uncertain timeout, to avoid duplicate assignments, cleaning, repairs or replies.

## Verification and limitations
The local test suite currently contains 21 tests and passes. These tests use simulated data and cover the known failures, notice parsing/deadlines, room suitability, reservation protection, cleaner/repair capacity, safety/refund escalation, event cursor handling and timing conversions.

Optional Groq AI is used only as an asynchronous second opinion on notices; it cannot widen an explicit rule-based room/floor restriction. Guest messages are classified and answered immediately by local rules, so a slow AI response cannot consume the guest reply deadline. The live hotel API has not been tested from this build because no hotel key or active challenge session is available here. Passing local tests does not guarantee a particular challenge score. Run one more practice day before the final and inspect the actual score and all `CRIT` notice alerts.

If a new notice is not clearly understood, read the original notice yourself and handle the requirement before its deadline. Do not blindly apply an AI suggestion or clear an active restriction.

## GitHub safety
Do not upload hotel API keys, Groq API keys, `hotel_state.json`, `hotel_run.log` or `hotel_events.jsonl`. Upload the notebook, source, README, tests and requirements only.
