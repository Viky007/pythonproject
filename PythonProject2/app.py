import cv2
import numpy as np
import pyttsx3
import time
from tensorflow.keras.models import load_model

# Labels for ASL alphabet (modify this list according to your dataset classes)
labels = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K',
    'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V',
    'W', 'X', 'Y', 'Z','space', 'nothing', 'del'
]

# Initialize text-to-speech engine
engine = pyttsx3.init()
engine.setProperty('rate', 150)

def text_to_speech(text):
    engine.say(text)
    engine.runAndWait()

def preprocess_frame(frame):
    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Resize to 28x28 as expected by model
    resized = cv2.resize(gray, (28, 28))
    # Normalize pixel values
    normalized = resized.astype('float32') / 255.0
    # Reshape to (1, 28, 28, 1) to feed the model
    reshaped = normalized.reshape(1, 28, 28, 1)
    return reshaped

def main():
    # Update model path to use .keras format
    model_path = r'C:\Users\vigne\PycharmProjects\PythonProject2\asl_cnn_model.keras'  # Make sure to save your model in this format

    print("Loading model...")
    try:
        model = load_model(model_path)
    except Exception as e:
        print("Error loading model:", e)
        print("If you have an .h5 model, consider converting it or downgrading Keras.")
        return

    cap = cv2.VideoCapture(0)  # Open webcam (0 = default camera)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    last_speech_time = 0
    speech_delay = 3  # seconds between speech outputs to avoid overlap
    last_pred_label = ""

    print("Starting real-time ASL recognition. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture frame from webcam. Exiting.")
            break

        # Flip frame horizontally for natural mirror-view
        frame = cv2.flip(frame, 1)

        # Define region of interest (ROI) for better accuracy, e.g., a box on frame for user to place hand
        x1, y1, x2, y2 = 100, 100, 300, 300
        roi = frame[y1:y2, x1:x2]

        # Preprocess the ROI for prediction
        processed_roi = preprocess_frame(roi)

        # Predict sign
        prediction = model.predict(processed_roi)
        class_index = np.argmax(prediction)
        confidence = prediction[0][class_index]
        pred_label = labels[class_index]

        # Display the ROI rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

        # Display prediction label and confidence on the frame
        text = f"{pred_label} ({confidence*100:.1f}%)"
        cv2.putText(frame, text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

        # Speak the recognized sign every few seconds if it changed
        current_time = time.time()
        if confidence > 0.8 and (pred_label != last_pred_label or current_time - last_speech_time > speech_delay):
            text_to_speech(pred_label)
            last_speech_time = current_time
            last_pred_label = pred_label

        # Show the webcam frame
        cv2.imshow("ASL Real-Time Recognition", frame)

        # Quit when 'q' key is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

