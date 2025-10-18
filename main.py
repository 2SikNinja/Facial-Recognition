import cv2
from fer import FER
import mediapipe as mp

print("Initializing emotion detector...")
emotionDetector = FER(mtcnn=True)
print("Emotion detector ready!")

print("Initializing MediaPipe Face Mesh...")
mpFaceMesh = mp.solutions.face_mesh
faceMesh = mpFaceMesh.FaceMesh(
    min_detection_confidence=0.5, min_tracking_confidence=0.5
)
mpDrawing = mp.solutions.drawing_utils
faceDrawingSpec = mpDrawing.DrawingSpec(thickness=1, circle_radius=1, color=(0, 255, 0))

print("Initializing MediaPipe Hands...")
mpHands = mp.solutions.hands
hands = mpHands.Hands(
    min_detection_confidence=0.7, min_tracking_confidence=0.7, max_num_hands=2
)
handDrawingSpec = mpDrawing.DrawingSpec(
    thickness=2, circle_radius=2, color=(0, 255, 255)
)

print("Initializing MediaPipe Pose...")
mpPose = mp.solutions.pose
pose = mpPose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
poseDrawingSpec = mpDrawing.DrawingSpec(
    thickness=2, circle_radius=3, color=(255, 0, 255)
)
print("MediaPipe ready!")

print("Opening camera...")
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("ERROR: Could not open camera!")
    exit()

print("Camera opened successfully!")
print("\n=== CALIBRATION MODE ===")
print("Please make a NEUTRAL face and press SPACE to capture baseline")
print("Press 'q' to quit anytime")

neutralBaseline = None
calibrated = False
frameCount = 0
currentEmotion = "neutral"
currentConfidence = 0.0

while True:
    success, frame = camera.read()

    if not success:
        print("Failed to read frame from camera")
        break

    frameRgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    faceResults = faceMesh.process(frameRgb)
    handResults = hands.process(frameRgb)
    poseResults = pose.process(frameRgb)

    if faceResults.multi_face_landmarks:
        for faceLandmarks in faceResults.multi_face_landmarks:
            mpDrawing.draw_landmarks(
                image=frame,
                landmark_list=faceLandmarks,
                connections=mpFaceMesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=faceDrawingSpec,
                connection_drawing_spec=faceDrawingSpec,
            )

    if handResults.multi_hand_landmarks:
        for handLandmarks in handResults.multi_hand_landmarks:
            mpDrawing.draw_landmarks(
                image=frame,
                landmark_list=handLandmarks,
                connections=mpHands.HAND_CONNECTIONS,
                landmark_drawing_spec=handDrawingSpec,
                connection_drawing_spec=handDrawingSpec,
            )

    if poseResults.pose_landmarks:
        mpDrawing.draw_landmarks(
            image=frame,
            landmark_list=poseResults.pose_landmarks,
            connections=mpPose.POSE_CONNECTIONS,
            landmark_drawing_spec=poseDrawingSpec,
            connection_drawing_spec=poseDrawingSpec,
        )

    if not calibrated:
        cv2.putText(
            frame,
            "Press SPACE to capture neutral face",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
    else:
        frameCount += 1

        if frameCount % 30 == 0:
            emotions = emotionDetector.detect_emotions(frame)

            if emotions and neutralBaseline:
                emotion = emotions[0]["emotions"]

                adjustedEmotions = {}
                for emotionName, score in emotion.items():
                    if emotionName in neutralBaseline:
                        baselineScore = neutralBaseline[emotionName]
                        difference = score - baselineScore

                        if emotionName == "happy":
                            boost = 1.5
                        elif emotionName == "neutral":
                            boost = 0.7
                        else:
                            boost = 1.2

                        adjustedScore = score + (difference * boost)
                        adjustedEmotions[emotionName] = max(0, adjustedScore)
                    else:
                        adjustedEmotions[emotionName] = score

                currentEmotion = max(adjustedEmotions, key=adjustedEmotions.get)
                currentConfidence = adjustedEmotions[currentEmotion]
            elif emotions:
                emotion = emotions[0]["emotions"]
                currentEmotion = max(emotion, key=emotion.get)
                currentConfidence = emotion[currentEmotion]

        text = f"{currentEmotion}: {currentConfidence:.2f}"
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Facial Expression Recognition", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break
    elif key == ord(" ") and not calibrated:
        baselineEmotions = emotionDetector.detect_emotions(frame)
        if baselineEmotions:
            neutralBaseline = baselineEmotions[0]["emotions"].copy()
            calibrated = True
            print("Neutral baseline captured!")
            print("Baseline emotions:", neutralBaseline)
            print("\n=== DETECTION MODE ACTIVE ===")

camera.release()
cv2.destroyAllWindows()
