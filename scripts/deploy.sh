#!/usr/bin/env bash
# Deploy to Cloud Run. WebSockets need a long request timeout and session affinity.
set -euo pipefail
PROJECT=$(gcloud config get-value project)
REGION=${REGION:-us-central1}
gcloud run deploy saakshi --source . --region "$REGION" --allow-unauthenticated \
  --service-account "saakshi-run@${PROJECT}.iam.gserviceaccount.com" \
  --timeout 3600 --session-affinity --min-instances 1 --max-instances 3 --cpu 2 --memory 1Gi \
  --set-env-vars "GOOGLE_CLOUD_PROJECT=${PROJECT},GOOGLE_CLOUD_LOCATION=${REGION},GOOGLE_GENAI_USE_VERTEXAI=true,GOOGLE_GENAI_USE_ENTERPRISE=true,LIVE_ENGINE=adk,LIVE_SILENCE_MS=300,LIVE_END_SENSITIVITY=high,STORE_BACKEND=firestore,DEV_TOOLS=false" \
  --update-secrets "EXOTEL_API_KEY=exotel-api-key:latest,EXOTEL_API_TOKEN=exotel-api-token:latest,SUPERVISOR_PASSCODE=supervisor-passcode:latest"
echo "Set the remaining EXOTEL_* and SEARCH_SERVING_CONFIG with: gcloud run services update saakshi --update-env-vars ..."
echo "Turn min-instances back to 0 after the demo to save credits."
