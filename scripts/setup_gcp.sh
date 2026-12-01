#!/usr/bin/env bash
# One-time Google Cloud setup. Run after redeeming the hackathon credits on your billing account.
set -euo pipefail
PROJECT=${1:?usage: setup_gcp.sh PROJECT_ID}
REGION=${REGION:-us-central1}
gcloud config set project "$PROJECT"
gcloud services enable run.googleapis.com aiplatform.googleapis.com firestore.googleapis.com \
  discoveryengine.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com
gcloud firestore databases create --location="$REGION" --type=firestore-native || true
gcloud iam service-accounts create saakshi-run --display-name="SAAKSHI Cloud Run" || true
SA="saakshi-run@${PROJECT}.iam.gserviceaccount.com"
for ROLE in roles/aiplatform.user roles/datastore.user roles/discoveryengine.viewer roles/secretmanager.secretAccessor; do
  gcloud projects add-iam-policy-binding "$PROJECT" --member="serviceAccount:$SA" --role="$ROLE" --condition=None >/dev/null
done
echo "Done. Next: set a budget alert in Billing > Budgets (for example 50% and 90% of \$100)."
