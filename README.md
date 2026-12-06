# SAAKSHI

A Gemini Live voice agent that calls the consumer before an electricity complaint ticket closes,
checks each item the crew marked as fixed, in the consumer's language, and sends each outcome to a
section supervisor for approval. Built for Build with Gemini: Shape What's Next (Track 3).

## Try it

- **Working prototype:** https://saakshi-789514651198.us-central1.run.app. The sign-in page lists two test
  accounts: **L1 support** (starts the calls) and **Supervisor** (approves or rejects each close or reopen).
  Phone calls ring a single tester's phone in this prototype; the console, call records, recordings, Approvals,
  Overview and Ask SAAKSHI are open to try.
- **Demo video (2 min):** https://youtu.be/PDZ9eItPjEQ
- **Results:** 36 simulated calls in five languages, 21 of them held out: 36 of 36 proposed actions correct, 0 false
  confirmations (see *Results* below). On real Exotel phone calls on 5 Dec 2026, SAAKSHI stopped talking within 450 ms
  in 6 of 7 interruptions (8, 138, 151, 212, 273 and 450 ms); the seventh, 1,991 ms, came during the greeting, which
  plays to the end so the consumer hears the AI and recording notice in full. Median reply time on real phone
  calls: 1.29 s over 10 turns.

## The problem

When a lineman marks a power complaint done, the ticket closes on that note alone. The consumer is the one person
who knows whether the power is back, and today nobody asks them. If the fix did not hold:

- **The consumer** is still without power while the ticket says fixed, and has to complain again.
- **The crew** makes a second trip for the same fault, with no link to the first visit.
- **L1 support** has no time to phone each consumer, in several languages, after each job.
- **The supervisor** sees good closure counts while repeat faults at one connection stay hidden.

## The solution

SAAKSHI (சாட்சி, "witness") phones the consumer before the ticket closes, checks each repair item with them in
their own language, keeps their exact words as evidence, and hands the decision to a supervisor.

1. **Lineman** marks the job done, with a note such as "Phase restored at gate pole".
2. **L1 support** clicks **Call consumer**. A person starts each call.
3. **SAAKSHI** calls on a real phone line, checks each checklist item, records each answer as confirmed, disputed
   or unclear with the consumer's words, and proposes close or reopen.
4. **The supervisor** hears the recording, reads the quotes and approves. Only this step changes a ticket.

On the same call, SAAKSHI also gives the consumer what they need: the section office number when a fix failed,
safety steps and an alert to staff on a sparking wire, the reason for a planned power cut, and a callback time when
they are busy.

**What it brings**

- **Consumers** are heard in their own language before their ticket closes, and a failed repair goes back to the
  crew without a second complaint.
- **Crews** get jobs back with the consumer's words attached, so the second visit starts from what is still wrong.
- **The section office** sees a crew scorecard with jobs marked done that nobody attended, and can ask SAAKSHI plain
  questions about crews and complaints.
- **The board** can switch it on for any state distributor through one config file.

**Built with Google Cloud:** Gemini Live API (gemini-3.8-live, native audio) through the Agent Development Kit,
Gemini Enterprise (Vertex AI Search data store for checklists, policy, glossary, contacts and outages), Gemini 2.5
Flash (second check on each "yes", call labels, English lines, Ask SAAKSHI), Cloud Run, Firestore, Cloud Storage,
Identity Platform and Secret Manager, with Exotel for the phone line. Built for 13 Indian languages and English;
tested in Tamil, Hindi, Telugu, Kannada, Bengali and English, including calls that mix them with English.

## Architecture

![SAAKSHI architecture on Google Cloud](docs/architecture/SAAKSHI_architecture.png)

One Cloud Run service sits between the phone line and Gemini: the media bridge, the ADK agent, the console, the
commit check and the audit trail. It calls the Gemini Live API, Gemini 2.5 Flash and the Gemini Enterprise data
store, and keeps its records in Firestore and Cloud Storage. The draw.io source is
`docs/architecture/SAAKSHI_architecture.drawio`.

## Run locally (no Google Cloud needed for the UI and tests)

```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
cp .env.example .env
python -m pytest -q tests            # scripted fake Live session, no network
```

## Run with Gemini Live (browser calls)

```bash
gcloud auth application-default login
# in backend/.env set GOOGLE_CLOUD_PROJECT, keep LOCATION=us-central1, STORE_BACKEND=memory
uvicorn app.main:app --port 8080 --reload
```
The console opens on a sign-in page (Google Cloud Identity Platform, email and password, self sign-up
off). Two accounts, listed with their roles in `backend/data/users.json`: **L1 support** starts calls,
**Supervisor** approves or rejects. The server checks the ID token and the role on each request; decisions
and the audit trail carry the signed-in account. Put `IDP_API_KEY`, `L1_PASSWORD` and `SUPERVISOR_PASSWORD`
in `.env`; `SHOW_LOGINS=true` prints both logins on the sign-in page (prototype access). Local scripts
(seed builder, evals) use `SUPERVISOR_PASSCODE` instead, and only while `DEV_TOOLS=true`. `DEV_TOOLS=true` shows **Reset ticket (dev)**, which puts a ticket back to Open
so you can test it again. Keep `DEV_TOOLS` off on Cloud Run.

To click through the console before Google Cloud is set up, set `DEV_TOOLS=true` and `LIVE_SCRIPTED=true`.
A scripted Tamil call stands in for Gemini: it listens to your mic, waits for you to finish, and stops when
you talk over it. Each screen shows a "Scripted test mode" banner, and Results leaves these calls out.

Each call is saved as a 16 kHz stereo WAV in `eval/results/audio/` (consumer left, agent right) and plays on
the review card. On Cloud Run that disk is temporary. The agent says the call is recorded.
Open http://localhost:8080 and sign in as L1 support. Open **Complaints**, pick a complaint under **To call**,
click **Call consumer** and answer as the consumer. When the call ends, the supervisor finds it in **Approvals**.

Set `LIVE_MODEL` in `.env` to a model from the current Vertex AI Live API model list.

## Deploy to Cloud Run

```bash
./scripts/setup_gcp.sh YOUR_PROJECT_ID
cd backend && python ../scripts/seed_firestore.py && cd ..
printf '%s' 'KEY'   | gcloud secrets create exotel-api-key --data-file=-
printf '%s' 'TOKEN' | gcloud secrets create exotel-api-token --data-file=-
printf '%s' 'PASSCODE' | gcloud secrets create supervisor-passcode --data-file=-
./scripts/deploy.sh            # MIN=1 ./scripts/deploy.sh keeps one instance warm
```

The service runs as one instance and scales to zero when idle. Exotel secrets are optional; the deploy
only wires them in once they exist. The sign-in passwords live in the `l1-password` and
`supervisor-password` secrets; the browser sign-in key (`IDP_API_KEY`, public by design, restricted to the
sign-in APIs and our sites) is read from `backend/.env`.

### Demo seed

`DEMO_SEED=true` (on in `deploy.sh`) starts the console with complaints at each stage: registered, with a crew,
ready to call, waiting for the supervisor, closed, reopened, rejected, escalated and unverified. The calls are real
Gemini Live calls through the SAAKSHI agent, made by `backend/scripts/make_showcase.py` with a simulated consumer
(Gemini 2.5 Flash from a scenario card, a macOS voice in Tamil, Telugu, Kannada, Hindi, Bengali or English, and
background noise). They are labelled as test calls in the console. With `DEMO_MODE=true`, one Tamil complaint is
always ready to call: after each call a fresh copy goes back under To call. On Firestore the seed is
written once, into an empty database. `DEMO_MODE=true` hides the "Not set up" notices on screen.

## Another distributor

The prototype is set up for TNPDCL. The distributor's name, complaint system, default and main languages and
sections live in `backend/data/discoms/<id>.json`. Add a file and set
`DISCOM=<id>`; the agent's prompt, the SMS sender and the console follow it.

## Gemini Enterprise grounding

SAAKSHI reads its completion checklists (one document per complaint type), verification policy (with safety
steps), consumer glossary, contacts and planned outages from a Gemini Enterprise (Vertex AI Search) data store. `cd backend && .venv/bin/python
scripts/setup_grounding.py PROJECT_ID` creates the data store `saakshi-grounding` and the search app
`saakshi-search`, loads the documents from `backend/data`, and prints the `SEARCH_SERVING_CONFIG` value;
`deploy.sh` sets it on Cloud Run. Run the script again after you edit those files.

The server loads the documents when it starts and refreshes them in the background every 5 minutes, so a
call does not wait on a lookup. Each proposal lists the documents it used, with id, version and source, and
Approvals shows them under the proposal ("Checked against checklist v2, policy v3, glossary v1 · Gemini
Enterprise data store"). If the data store is down, the server uses the local copy and the proposal says
"local copy".

## What SAAKSHI can tell the consumer

During the call SAAKSHI calls `lookup_help`, which searches the data store, when the conversation needs it:

- **Contact**: the consumer's section office (Assistant Engineer, by the complaint's section) and the helpline.
  SAAKSHI gives the section office number when a fix is disputed or when the consumer asks whom to call, and
  the SMS repeats it. The numbers in `backend/data/contacts.json` are fake (prototype).
- **Safety**: on a fallen or sparking wire or a shock, SAAKSHI reads the safety steps from the policy, gives the
  emergency number and marks the call urgent.
- **Planned outage**: if power goes off at fixed times, SAAKSHI checks `outages.json`. A planned shutdown in the
  consumer's area is explained, and supply items are recorded as unclear rather than disputed.
- **Callback time**: if someone else answers or the consumer cannot talk, SAAKSHI records when to call back
  (`record_callback_time`). The proposal is "call again", and L1's list shows the time.

SAAKSHI may only say a phone number from the contacts document. After the call the server checks each
number SAAKSHI said; any other number is flagged in red on the proposal and the call is not "clean".

The supervisor also sees earlier complaints at the same service connection (`data/complaint_history.json`,
standing in for Minnagam's history): "Repeat fault: 3rd complaint of this kind in 30 days".

## Exotel (phone calls)

Trial: 7 days, about ₹500 credit, outbound only to whitelisted numbers.
1. Whitelist your number and your testers' numbers.
2. Create a call flow with the Voicebot applet pointing to `wss://<cloud-run-url>/ws/exotel`.
3. Set `EXOTEL_*` env vars, including `EXOTEL_SAMPLE_RATE` from your AgentStream settings.
   After the goodbye plays, the server closes the stream; check that your flow hangs up when the Voicebot
   applet ends (no applet after it).
4. In the console, open the complaint under **Complaints** and click **Call consumer**. The same
   live view as a browser call (checklist, transcript, interruptions) follows the phone call via `/ws/watch`.
Message field names and chunk sizes live in `backend/app/exotel.py`; check them against Exotel's docs first.

### SMS to the consumer (optional)

After a supervisor approves or rejects, the review card drafts an SMS in the consumer's language (Tamil,
Hindi and English templates in `backend/app/messages.py`; other languages get English with a note). A supervisor sends it
with **Send SMS**, at most once; the agent cannot send it. Set `EXOTEL_SMS_SENDER`
and, for India, `EXOTEL_DLT_ENTITY_ID`; DLT also needs each template registered, so edits to the text can
be refused by the operator. Until SMS is set up the draft is kept with the review and in the audit trail.

## Console

- **Overview**: queue size, calls, held-out false confirmations, barge-in and reply p95 (measured at
  server), false cut-offs, what was proposed, calls by language, recent activity.
  - **Ask SAAKSHI**: questions in plain words ("Which crews have the most jobs not fixed?"). Gemini 2.5 Flash
    answers from the complaints, calls, decisions and documents, with ticket numbers. It has no tools and
    cannot change anything.
  - **Crew scorecard**: for each section and lineman, the jobs marked done that SAAKSHI checked, and how
    many the consumer said were not fixed.
- **Approvals** (supervisor): the proposal and one decision button, the call recording as a waveform with markers for
  each answer and interruption, the officer's claim next to the consumer's answer, a transcript that follows
  playback (click a line to jump), the ticket's audit trail, and the SMS after a decision.
- **Complaints** (L1 support; a simulated complaint system standing in for Minnagam): complaints to call are
  pinned at the top. After a call, each complaint shows a read-only call summary: the items, the consumer's
  words, the recording, the transcript, and the decision and SMS once the supervisor decides. Each
  complaint shows its stages: Registered, With crew, SAAKSHI call, Supervisor, Done. A reopened complaint goes
  back to its crew; an unverified one can be called again. None of these steps can close or reopen a ticket.
- **Audit trail**: each step for each ticket (officer's report, call, each answer, proposal, decision,
  message), append-only, with CSV export.

## How we measure

- **Run evals without `--reload`.** A reload kills any call in progress. With `STORE_BACKEND=memory` the store
  is saved to `eval/results/store.json` after each call and decision and on shutdown, and reloaded on
  start, so a restart keeps the calls. Delete that file to start clean.
- Reply latency per turn: end of the consumer's speech → first audio of the agent's next turn.
- Barge-in per interruption: consumer starts talking over agent audio → server tells the caller to stop
  playback (Gemini's `interrupted`, or our own clear if Gemini had already finished the turn).
- The server stops playback itself only after 250 ms of steady speech above the noise floor, so short
  TV or traffic bursts don't cut the agent off. False cut-offs (agent stopped, no consumer words followed)
  are counted per call and shown on the **Overview**; S23 checks it with a labelled TV burst.
- Both are measured at the server from audio frame arrival times, so the network leg to the phone or
  browser is not included. Both appear per turn in `call.turns`, as p50/p95 on the **Overview**, and in `score.py`.
- Confirmation accuracy: run the scenarios in `eval/scenarios.json`, log each call in
  `eval/results/runs.jsonl`, then `python eval/score.py http://localhost:8080 holdout`.
  There are 2 dev and 21 held-out scenarios; press **Reset ticket (dev)** before each call.

### Results, simulated consumer (5 Dec 2026)

`backend/scripts/run_eval.py <set>` runs each scenario as a real Gemini Live call through the SAAKSHI ADK agent:
`holdout` (21 held-out scenarios), `features` (5 that check what SAAKSHI tells the consumer) and `personas`
(10 moods: in a hurry, elderly, angry, sceptical, chatty, off-topic, many questions). Gemini 2.5 Flash plays the
consumer from the scenario card only (it does not see the expected outcomes), macOS `say` gives it a voice in the
consumer's language, and a synthetic noise bed (fan, rain, traffic, TV speech, cooker whistle) runs 20 dB below
the voice. A judge model scores each call 1 to 5 on listening, mood, answering questions, sounding natural and the
closing. Transcripts and stores are in `eval/results/synthetic-<set>/`;
`python eval/score.py eval/results/synthetic-holdout/store.json holdout` prints the table. The agent was tuned on
earlier runs of these scenarios, so the human test calls are the clean held-out test.

| Measure | Held-out (21) | Features (5) | Personas (10) |
|---|---|---|---|
| False confirmations | 0 | 0 | 0 |
| Proposed action correct | 21 of 21 | 5 of 5 | 10 of 10 |
| Item outcomes as labelled | 33 of 33 | 8 of 8 | 18 of 18 |
| Handoff to a human correct | 4 of 4 | 1 of 1 | |
| Contact number given when asked | | 2 of 2 | 1 of 1 |
| Safety steps on danger, planned outage looked up, callback time | | 1 of 1 each | |
| Call label as expected (e.g. not attended) | | | 2 of 2 |
| Phone numbers said that are not in the contacts document | 0 | 0 | 0 |
| Call quality, judge mean (listened / mood / answered / natural / closing) | 3.4 / 3.5 / 3.7 / 3.3 / 3.7 | 4.4 / 4.2 / 4.4 / 3.8 / 3.8 | 3.5 / 3.5 / 3.8 / 3.1 / 3.2 |
| Reply time, end of speech to first agent audio | p50 1967 ms, p95 3939 ms | p50 1938 ms, p95 4163 ms | p50 1824 ms, p95 2909 ms |
| Barge-in, consumer starts talking to agent audio stopped | p50 416 ms | | p50 163 ms, p95 363 ms |

The lowest quality scores come from callers who repeat one sentence word for word (S20, P10: "I want the AE"):
the outcome is right and SAAKSHI gives the office number, but the judge scores the loop 1 to 2.

How SAAKSHI keeps false confirmations at 0. Each "confirmed" passes these checks:
1. Facts, in code (`record_evidence`, `tools.py`): the quoted words were said on the call, one short yes cannot
   confirm two items, SAAKSHI asks each item before the call closes, and after three refusals it records the item
   "unclear" so the call cannot loop.
2. Meaning, by a second model (`verify.py`, Gemini 2.5 Flash): during the call it reads each confirmed item
   against the checklist (with its "not confirmed if" line from the data store) and the whole call. A hedge
   ("I think so"), a "go ahead" or the reply to "do you have a minute?" is not a yes. If it is not a clear yes,
   SAAKSHI asks once more before closing; an item gets one re-ask at most.
3. The goodbye comes from the server (`closing()`), built from the same rules as the supervisor's proposal, so
   SAAKSHI cannot say "will be closed" when the proposal is a reopen.
4. The supervisor approves each close or reopen.

The prompt follows Google's Live API guidance (persona, conversation rules, steps, guardrails; tool conditions in
the tool descriptions). Live settings from the same guidance: proactive audio, transcription with the consumer's
language and a word list, session resumption, 40 ms audio chunks. Line guardrails: the fixed greeting per language,
caller audio held until it starts, greeting resent after 8 s, one reconnect if Gemini drops the session, a nudge to
ask the consumer to turn the TV down after 12 s of silence on a busy line, the noise gate (stricter while SAAKSHI
speaks; TV calls stall without it, even with proactive audio), and low start-of-speech sensitivity.
gemini-3.8-live does not support thinking settings, which bounds reply time.
