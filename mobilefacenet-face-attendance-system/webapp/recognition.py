# recognition.py - face registration, recognition and Redis storage for the Streamlit application.
#
# Face model: detector (det_500m by default, det_10g selectable) -> 5-point alignment ->
# MobileFaceNet512_model.pth, loaded from the evaluation folder of this repository.
#
# Environment variables
#   REDIS_HOST, REDIS_PORT, REDIS_PASSWORD   Redis connection (required; credentials are never stored in the code)
#   ATT_ROOT_DIR     folder with fr_core.py, config.json and the model weights (default: ../evaluation)
#   ATT_DETECTOR     det_500m (default) or det_10g
#   ATT_RECOGNIZER   custom_rgb (default, the order used in training) or custom_bgr
#   ATT_DET_SIZE     detector input size, default 640 (320 or 480 are faster)
#
# Embeddings of different recognisers are not compatible. After changing ATT_RECOGNIZER or the weights,
# the registered students have to be registered again (see backup_and_clear_registrations).

import os
import sys
import json
import numpy as np
import pandas as pd
import cv2  # type: ignore
import redis  # type: ignore

import time
from datetime import datetime

from sklearn.metrics import pairwise  # type: ignore

# ---------------------------------------------------------------- face model location
ROOT_DIR = os.environ.get("ATT_ROOT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "evaluation"))
ROOT_DIR = os.path.abspath(ROOT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

db_name = 'face:db'
log_name = 'logs:db'


# ---------------------------------------------------------------- Redis (credentials from environment)
def _redis_from_env():
    missing = [k for k in ("REDIS_HOST", "REDIS_PORT", "REDIS_PASSWORD") if not os.environ.get(k)]
    if missing:
        raise RuntimeError("Missing environment variables: " + ", ".join(missing))
    return redis.StrictRedis(host=os.environ["REDIS_HOST"], port=int(os.environ["REDIS_PORT"]),
                             password=os.environ["REDIS_PASSWORD"])


r = _redis_from_env()


# Retrieve Data from database
def retrieve_data(name):
    retrieve_dict = r.hgetall(name)
    retrieve_series = pd.Series(retrieve_dict, dtype=object)
    retrieve_series = retrieve_series.apply(lambda x: np.frombuffer(x, dtype=np.float32))
    index = retrieve_series.index
    index = list(map(lambda x: x.decode(), index))
    retrieve_series.index = index
    retrieve_df = retrieve_series.to_frame().reset_index()
    retrieve_df.columns = ['name_id', 'facial_features']

    # Handle cases where the split does not result in exactly two elements
    def safe_split(x):
        parts = x.split('@')
        if len(parts) == 2:
            return pd.Series(parts)
        else:
            return pd.Series([x, 'Unknown'])  # or another default value

    if len(retrieve_df) == 0:
        return pd.DataFrame(columns=['Name', 'ID', 'facial_features'])
    retrieve_df[['Name', 'ID']] = retrieve_df['name_id'].apply(safe_split)
    return retrieve_df[['Name', 'ID', 'facial_features']]


# ---------------------------------------------------------------- face model (detector + alignment + MobileFaceNet)
class _LazyFaceModel:
    """Loads the pipeline on first use; get(image) returns a list of dicts with 'bbox' and 'embedding'."""

    def __init__(self):
        self._pipe = None
        self.info = {}

    def _load(self):
        import fr_repro as rp
        import fr_core as fc
        cfg = rp.load_config(os.path.join(ROOT_DIR, "config.json"))
        det_name = os.environ.get("ATT_DETECTOR", "det_500m")
        rec_name = os.environ.get("ATT_RECOGNIZER", "custom_rgb")
        size = int(os.environ.get("ATT_DET_SIZE", "640"))
        det = fc.build_detector(cfg, det_name, det_size=(size, size))
        rec = fc.build_recognizer(cfg, rec_name)
        self._pipe = fc.FacePipeline(det, rec)
        self.info = {"detector": det_name, "recognizer": rec_name, "det_size": size,
                     "weights_sha256": rp.sha256_file(cfg["model_weights"])}
        print("[recognition] model loaded:", self.info)

    def get(self, img_bgr, max_num=0):
        if self._pipe is None:
            self._load()
        return self._pipe.get(img_bgr, max_num=max_num)

    @property
    def timing(self):
        return None if self._pipe is None else self._pipe.timing


face_model = _LazyFaceModel()


# ML Search Algorithm
def ml_search_algorithm(dataframe, feature_column, test_vector, name_id=['Name', 'ID'], thresh=0.5):
    """
    Cosine similarity based search algorithm
    """
    # Get dataframe
    dataframe = dataframe.copy()
    if len(dataframe) == 0:
        return 'Unknown', 'Unknown'
    # Face embedding dataframe and convert into array
    X_list = dataframe[feature_column].tolist()
    x = np.asarray(X_list)

    # Calculate cosine similarity
    cosine_similar = pairwise.cosine_similarity(x, test_vector.reshape(1, -1))
    cosine_array = np.array(cosine_similar).flatten()
    dataframe['cosine'] = cosine_array

    # Filter the data using thresh
    filtered_data = dataframe.query(f'cosine >= {thresh}')
    if len(filtered_data) > 0:
        # Get the person name
        filtered_data.reset_index(drop=True, inplace=True)
        argmax = filtered_data['cosine'].argmax()
        p_name, p_id = filtered_data.loc[argmax][name_id]
    else:
        p_name = 'Unknown'
        p_id = 'Unknown'

    return p_name, p_id


# Real Time Prediction
class realPrediction:
    def __init__(self):
        self.logs = dict(name=[], id=[], current_time=[])

    def reset_dict(self):
        self.logs = dict(name=[], id=[], current_time=[])

    def saveLogs_redis(self):
        # Create a logs dataframe
        dataframe = pd.DataFrame(self.logs)
        # Drop the duplicate name
        dataframe.drop_duplicates('name', inplace=True)
        # Push data to Redis list
        name_list = dataframe['name'].tolist()
        id_list = dataframe['id'].tolist()
        ctime_list = dataframe['current_time'].tolist()
        encoded_data = []
        for name, id, ctime in zip(name_list, id_list, ctime_list):
            if name != 'Unknown':
                concat_string = f"{name}@{id}@{ctime}"
                encoded_data.append(concat_string)

        if len(encoded_data) > 0:
            r.lpush(log_name, *encoded_data)

        self.reset_dict()

    def face_prediction(self, test_image, dataframe, feature_column, name_id=['Name', 'ID'], thresh=0.5):
        current_time = str(datetime.now())
        # Detect, align and embed the faces of the test image
        results = face_model.get(test_image)
        test_copy = test_image.copy()
        # Extract each embedding and pass to ml_search_algorithm
        for res in results:
            x1, y1, x2, y2 = res['bbox'].astype(int)
            embeddings = res['embedding']
            p_name, p_id = ml_search_algorithm(dataframe, feature_column, test_vector=embeddings, name_id=name_id, thresh=thresh)
            if p_name == 'Unknown':
                color = (0, 0, 255)  # bgr
            else:
                color = (255, 204, 0)

            cv2.rectangle(test_copy, (x1, y1), (x2, y2), color)
            text_gen = p_name
            cv2.putText(test_copy, text_gen, (x1, y1), cv2.FONT_HERSHEY_DUPLEX, 0.7, color, 2)
            cv2.putText(test_copy, current_time, (x1, y2 + 10), cv2.FONT_HERSHEY_DUPLEX, 0.7, color, 2)
            # Save info in logs dict
            self.logs['name'].append(p_name)
            self.logs['id'].append(p_id)
            self.logs['current_time'].append(current_time)

        return test_copy


# Registration Form
class NewRegistration:
    def __init__(self):
        self.sample = 0

    def reset(self):
        self.sample = 0

    def get_embedding(self, frame):
        # Best-scoring face only
        results = face_model.get(frame, max_num=1)
        embeddings = None
        for res in results:
            self.sample += 1
            x1, y1, x2, y2 = res['bbox'].astype(int)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 1)
            # Put text samples info
            text = f"samples = {self.sample}"
            cv2.putText(frame, text, (x1, y1), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 0), 2)
            # Facial features
            embeddings = res['embedding']

        return frame, embeddings

    def save_data_in_redis_db(self, name, id):
        # Validate name
        if name is not None:
            if name.strip() != '':
                key = f'{name}@{id}'
            else:
                return 'name_false'
        else:
            return 'name_false'

        # If embedding.txt exists
        if 'embedding.txt' not in os.listdir():
            return 'file_false'

        # Load "embedding.txt"
        x_array = np.loadtxt('embedding.txt', dtype=np.float32)  # Flatten array

        # Convert into array (proper shape)
        received_samples = int(x_array.size / 512)
        x_array = x_array.reshape(received_samples, 512)
        x_array = np.asarray(x_array)

        # Calculate mean embeddings
        x_mean = x_array.mean(axis=0)
        x_mean = x_mean.astype(np.float32)
        x_mean_bytes = x_mean.tobytes()

        # Save this into Redis database
        r.hset(name=db_name, key=key, value=x_mean_bytes)

        # Remove old file
        try:
            os.remove('embedding.txt')
            print("File deleted successfully")
        except Exception as e:
            print(f"Error deleting file: {e}")
        self.reset()

        return True

    def delete_data(self, name, id):
        # Validate name
        if name is not None:
            if name.strip() != '':
                key_to_del = f'{name}@{id}'
            else:
                return 'name_false'
        else:
            return 'name_false'

        r.hdel(db_name, key_to_del)
        return True


# ---------------------------------------------------------------- maintenance helper
def backup_and_clear_registrations(backup_path="redis_registrations_backup.json", clear=False):
    """Save every registered student (name@id -> embedding) to a JSON file; optionally delete them from Redis.
    Use it before re-registering the students with a different recogniser."""
    d = r.hgetall(db_name)
    out = {k.decode(): np.frombuffer(v, dtype=np.float32).tolist() for k, v in d.items()}
    with open(backup_path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    n = len(out)
    if clear and n:
        r.delete(db_name)
    return n
