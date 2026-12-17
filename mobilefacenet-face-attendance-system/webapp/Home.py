# Home.py
import streamlit as st # type: ignore
from streamlit_webrtc import webrtc_streamer # type: ignore
import av # type: ignore
import time
import cv2 # type: ignore
import recognition
import numpy as np
import tempfile
import os

st.set_page_config(page_title='Attendance System', layout='wide')
st.header('FACE RECOGNITION BASED ATTENDANCE SYSTEM (MobileFaceNet Model)')
st.text(' ')

with st.spinner("Connecting to Redis db ..."):
    pass  # Recognition module is imported above

db_name = 'face:db'

tab1, tab2, tab3 = st.tabs(['Real-Time Face Prediction', 'Upload Video for Prediction', 'Upload Images for Prediction'])

with tab1:
    st.success("Database and Models have been connected SUCCESSFULLY!!!")    
    st.subheader('Real-Time Face Prediction')

    # Retrieve data from Redis db
    redis_face_db = recognition.retrieve_data(name=db_name)
    # time in sec
    screen_waitTime = 10 
    startTime = time.time()
    prediction = recognition.realPrediction()

    # Real Time Prediction
    def video_frame_callback(frame):
        global startTime
        input_Image = frame.to_ndarray(format="bgr24")
        
        # Start timing for FPS calculation
        start_time = time.time()
        
        # Face prediction
        image_predicted = prediction.face_prediction(input_Image, redis_face_db, 'facial_features', ['Name', 'ID'], thresh=0.5)
        
        # End timing for FPS calculation
        end_time = time.time()
        fps = 1 / (end_time - start_time)
        
        # Add FPS text on the predicted image
        cv2.putText(image_predicted, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
        
        timenow = time.time()
        difference = timenow - startTime
        if difference >= screen_waitTime:
            prediction.saveLogs_redis()
            startTime = time.time()
            print('Save prediction to redis db')

        return av.VideoFrame.from_ndarray(image_predicted, format="bgr24")

    webrtc_streamer(key="Prediction", video_frame_callback=video_frame_callback,
                    rtc_configuration={
                        "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
                    })

with tab2:
    st.subheader('Upload Video for Prediction')
    uploaded_file = st.file_uploader("Choose a video file", type=["mp4", "avi", "mov"])

    if uploaded_file is not None:
        # Save the uploaded video to a temporary location
        with tempfile.NamedTemporaryFile(delete=False) as tfile:
            tfile.write(uploaded_file.read())
            temp_video_path = tfile.name

        # Open the video file using OpenCV
        cap = cv2.VideoCapture(temp_video_path)
        
        if not cap.isOpened():
            st.error("Error: Cannot open video file.")
        else:
            st.text("Processing video... Please wait.")
            
            # Frame rate of the video
            frame_rate = int(cap.get(cv2.CAP_PROP_FPS))

            # Prepare a placeholder for the video
            video_placeholder = st.empty()

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                # Apply face prediction to the current frame
                image_predicted = prediction.face_prediction(frame, redis_face_db, 'facial_features', ['Name', 'ID'], thresh=0.5)

                # Convert the predicted image to RGB for displaying in Streamlit
                image_rgb = cv2.cvtColor(image_predicted, cv2.COLOR_BGR2RGB)

                # Use the placeholder to display the video with bounding boxes and names
                video_placeholder.image(image_rgb, channels="RGB")

                # Delay to simulate real-time video play
                time.sleep(1 / frame_rate)

            # Release the video capture and delete the temporary file
            cap.release()
            os.remove(temp_video_path)

            # Save logs after video processing is done
            prediction.saveLogs_redis()

            # Display success message
            st.success("Successfully processed and predicted the video!")

with tab3:
    st.subheader('Upload Images for Prediction')
    uploaded_files = st.file_uploader("Choose images", type=["jpg", "png"], accept_multiple_files=True)
    
    if uploaded_files:
        image_placeholder = st.empty()
        for uploaded_file in uploaded_files:
            bytes_data = uploaded_file.read()
            nparr = np.fromstring(bytes_data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            # Apply face prediction to the current frame
            image_predicted = prediction.face_prediction(img, redis_face_db, 'facial_features', ['Name', 'ID'], thresh=0.5)

            # Convert the predicted image to RGB for displaying in Streamlit
            image_rgb = cv2.cvtColor(image_predicted, cv2.COLOR_BGR2RGB)
            
            # Use the placeholder to display the predicted image
            image_placeholder.image(image_rgb, channels="RGB", caption=f"Processed: {uploaded_file.name}")
        
        # Save logs after all images have been processed
        prediction.saveLogs_redis()
        st.success("Successfully processed and predicted all uploaded images.")
