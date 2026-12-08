import time
import requests

HOST = "http://127.0.0.1:11434"
MODEL = "medgemma2:26b-q4_K_M"
SYSTEM = (
    "You are a medical scribe summarizing a simulated outpatient visit for clinician review. "
    "Write a concise SOAP draft with four labeled sections. Use only the supplied dialogue. "
    "Determine roles from context if speaker labels are anonymous. Preserve who reported a fact "
    "when relevant. Preserve uncertainty, negations, medication names and doses, timing, and follow-up. "
    "Separate reported symptoms from observed findings. Only include assessments and plans stated in the visit. "
    "Do not invent normal exam findings, diagnoses, prescriptions or advice. If information is absent, say not documented. "
    "Output the note only."
)
OPTIONS = {
    "temperature": 0,
    "seed": 111,
    "num_ctx": 16384,
    "num_predict": 720,
    "num_thread": 16,
}


def get_note(transcript):
    body = {
        "model": MODEL,
        "stream": False,
        "think": False,
        "keep_alive": "20m",
        "options": OPTIONS,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Transcript of the visit:\n" + transcript},
        ],
    }
    for attempt in range(3):
        try:
            resp = requests.post(HOST + "/api/chat", json=body, timeout=(10, 240))
            resp.raise_for_status()
            result = resp.json()
            if not result.get("message", {}).get("content", "").strip():
                raise ValueError(
                    "Empty model response: "
                    + str(
                        {
                            k: result.get(k)
                            for k in ["error", "done_reason", "eval_count"]
                        }
                    )
                )
            return result
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
