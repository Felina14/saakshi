#!/usr/bin/env bash
# Deploy to Cloud Run. WebSockets need a long request timeout and session affinity.
# Call recordings go to the Cloud Storage bucket <project>-recordings, mounted at /recordings (survive deploys).
# One instance on purpose: live-call watching (/ws/watch) is in-process, and it caps cost.
# Scales to zero when idle; set MIN=1 for the demo day (about $4/day at 2 vCPU), then back to 0.
set -euo pipefail
PROJECT=$(gcloud config get-value project)
REGION=${REGION:-us-central1}
MIN=${MIN:-0}
SECRETS="SUPERVISOR_PASSCODE=supervisor-passcode:latest"
# Console sign-in (Identity Platform): the two account passwords are shown on the sign-in page (SHOW_LOGINS)
if gcloud secrets describe l1-password >/dev/null 2>&1; then
  SECRETS="${SECRETS},L1_PASSWORD=l1-password:latest,SUPERVISOR_PASSWORD=supervisor-password:latest"
fi
# Non-secret Exotel settings come from backend/.env, so a redeploy keeps them (key and token are secrets)
EXO=""
for k in EXOTEL_SID EXOTEL_SUBDOMAIN EXOTEL_CALLER_ID EXOTEL_FLOW_URL EXOTEL_SAMPLE_RATE DEMO_PHONE IDP_API_KEY; do
  v=$(grep -E "^${k}=" backend/.env 2>/dev/null | head -1 | cut -d= -f2- | sed -E 's/[[:space:]]+#.*$//; s/[[:space:]]*$//')
  [ -n "$v" ] && EXO="${EXO},${k}=${v}"
done
if gcloud secrets describe exotel-api-key >/dev/null 2>&1; then
  SECRETS="${SECRETS},EXOTEL_API_KEY=exotel-api-key:latest,EXOTEL_API_TOKEN=exotel-api-token:latest"
fi
gcloud run deploy saakshi --source . --region "$REGION" --allow-unauthenticated \
  --service-account "saakshi-run@${PROJECT}.iam.gserviceaccount.com" \
  --timeout 3600 --session-affinity --min-instances "$MIN" --max-instances 1 --cpu 2 --memory 1Gi \
  --execution-environment gen2 \
  --add-volume "name=recordings,type=cloud-storage,bucket=${PROJECT}-recordings" \
  --add-volume-mount "volume=recordings,mount-path=/recordings" \
  --set-env-vars "GOOGLE_CLOUD_PROJECT=${PROJECT},GOOGLE_CLOUD_LOCATION=${REGION},GOOGLE_GENAI_USE_VERTEXAI=true,GOOGLE_GENAI_USE_ENTERPRISE=true,LIVE_ENGINE=adk,LIVE_SILENCE_MS=300,LIVE_END_SENSITIVITY=high,STORE_BACKEND=firestore,DEV_TOOLS=false,DEMO_SEED=${DEMO_SEED:-true},DEMO_MODE=${DEMO_MODE:-true},SHOW_LOGINS=${SHOW_LOGINS:-true},RECORDINGS_DIR=/recordings,SEARCH_SERVING_CONFIG=${SEARCH_SERVING_CONFIG:-projects/${PROJECT}/locations/global/collections/default_collection/engines/saakshi-search/servingConfigs/default_search}${EXO}" \
  --update-secrets "$SECRETS"
echo "Set any other EXOTEL_* with: gcloud run services update saakshi --update-env-vars ..."
