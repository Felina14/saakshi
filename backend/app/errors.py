"""Turn raw call failures into what happened and what to do next."""


def explain(reason: str) -> str:
    r = reason.lower()
    if "has not been used in project" in r or "is disabled" in r or "your-project-id" in r:
        return ("Gemini is not set up for this Google Cloud project. Set GOOGLE_CLOUD_PROJECT in backend/.env, "
                "run scripts/setup_gcp.sh, restart the server, then reset the ticket and call again.")
    if "defaultcredentialserror" in r or "could not automatically determine credentials" in r or "reauth" in r:
        return ("The server has no Google Cloud login. Run: gcloud auth application-default login, "
                "restart the server, then call again.")
    if "not found" in r and ("model" in r or "publisher" in r):
        return ("The Live model name was not found. Check LIVE_MODEL in backend/.env against the Vertex AI "
                "Live API model list, restart, then call again.")
    if "permission" in r or "403" in r:
        return "Google Cloud refused the request (permission denied). Check the project's IAM roles, then call again."
    if "quota" in r or "resource_exhausted" in r or "429" in r:
        return "Gemini quota is used up for now. Wait a minute, then reset the ticket and call again."
    if "closed by the server" in r or "connectionclosed" in r or "1011" in r:
        return "The Gemini session dropped mid-call. Reset the ticket and call again; if it repeats, check the server log."
    return "The call stopped because of an error on the server. Check the server log, then reset the ticket and call again."
