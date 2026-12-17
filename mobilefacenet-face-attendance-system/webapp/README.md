# Web application

Streamlit front end (`Home.py`) and the recognition module (`recognition.py`). Student templates and the attendance log are stored in Redis.

## Components

* Camera stream: `streamlit-webrtc` (WebRTC with a STUN server), processed on the server.
* Face model: detector (det_500m by default, det_10g selectable), 5-point alignment and the MobileFaceNet512 weights from `../evaluation`.
* Matching: cosine similarity between the face embedding and the mean template of every registered student, threshold 0.5.
* Redis: hash `face:db` (key `name@id`, 512-dimensional float32 mean template) and list `logs:db` (`name@id@timestamp`). The log is de-duplicated by name and Unknown faces are not logged.

The application has no user authentication and no liveness check.

## Setup

```
python -m pip install -r ../requirements.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

The InsightFace detector files are downloaded by `../evaluation/00_setup_check.ipynb`.

Environment variables (Windows Command Prompt syntax, values are placeholders):

```
set REDIS_HOST=<host>
set REDIS_PORT=<port>
set REDIS_PASSWORD=<password>
streamlit run Home.py
```

| variable | default | meaning |
|---|---|---|
| `ATT_ROOT_DIR` | `../evaluation` | folder with `fr_core.py`, `config.json` and `models/` |
| `ATT_DETECTOR` | `det_500m` | `det_500m` or `det_10g` |
| `ATT_RECOGNIZER` | `custom_rgb` | `custom_rgb` or `custom_bgr` |
| `ATT_DET_SIZE` | `640` | detector input size (320 or 480 are faster) |

Embeddings of different recognisers are not compatible. After changing `ATT_RECOGNIZER` or the weights, register the students again.
`recognition.backup_and_clear_registrations(path, clear=False)` writes the stored templates to a JSON file and optionally clears the database.
