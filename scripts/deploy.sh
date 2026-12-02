#!/usr/bin/env bash
# Deploy to Cloud Run. WebSockets need a long request timeout and session affinity.
# One instance on purpose: live-call watching (/ws/watch) is in-process, and it caps cost.
# Scales to zero when idle; set MIN=1 for the demo day (about $4/day at 2 vCPU), then back to 0.
set -euo pipefail
PROJECT=$(gcloud config get-value project)
REGION=${REGION:-us-central1}
MIN=${MIN:-0}
SECRETS="SUPERVISOR_PASSCODE=supervisor-passcode:latest"
if gcloud secrets describe exotel-api-key >/dev/null 2>&1; then
  SECRETS="${SECRETS},EXOTEL_API_KEY=exotel-api-key:latest,EXOTEL_API_TOKEN=exotel-api-token:latest"
fi
gcloud run deploy saakshi --source . --region "$REGION" --allow-unauthenticated \
  --service-account "saakshi-run@${PROJECT}.iam.gserviceaccount.com" \
  --timeout 3600 --session-affinity --min-instances "$MIN" --max-instances 1 --cpu 2 --memory 1Gi \
  --set-env-vars "GOOGLE_CLOUD_PROJECT=${PROJECT},GOOGLE_CLOUD_LOCATION=${REGION},GOOGLE_GENAI_USE_VERTEXAI=true,GOOGLE_GENAI_USE_ENTERPRISE=true,LIVE_ENGINE=adk,LIVE_SILENCE_MS=300,LIVE_END_SENSITIVITY=high,STORE_BACKEND=firestore,DEV_TOOLS=false,DEMO_SEED=${DEMO_SEED:-true},DEMO_MODE=${DEMO_MODE:-true}" \
  --update-secrets "$SECRETS"
echo "Set the remaining EXOTEL_* and SEARCH_SERVING_CONFIG with: gcloud run services update saakshi --update-env-vars ..."
