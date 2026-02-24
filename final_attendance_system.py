import cv2
import numpy as np
from mtcnn import MTCNN
from keras_facenet import FaceNet
from scipy.spatial.distance import cosine
import csv
from datetime import datetime
import os
import pickle

'''
Pickle is Python’s built-in way to:

Save objects (like dictionaries)

Load them back later

It preserves:

NumPy arrays

Dictionaries

Complex data structures
'''



'''
Changes made:

Create CSV file to store names. 
Uses Pickle to store face data.

'''
#Create objects to detect face and create embeddings from modules


detector = MTCNN()
embedder = FaceNet()
embeddings_file = "embeddings.pkl"
# Dictionary to store known faces
# pickle helps store data
if os.path.exists(embeddings_file):
    with open(embeddings_file, "rb") as f:
        known_faces = pickle.load(f)
    print("Loaded saved faces.")
else:
    known_faces = {}

# Attendance set (to avoid duplicate marking). Set is a data structure that only stores unique values.
attendance = set()


#Create object cap to access camera
cap = cv2.VideoCapture(0)

print("Press 's' to register a face.")
print("Press 'q' to quit.")

file_name = "attendance.csv"

# Create file with header if it doesn't exist
if not os.path.exists(file_name):
    with open(file_name, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Name", "Time"])

#Begin loop.
while True:
    #Frame reads frames.
    ret, frame = cap.read()
    if not ret:
        break

    #Convert frame from RGB to BGR.
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) 
    try:
        faces = detector.detect_faces(rgb_frame)
    except Exception as e:
        print("Detection error:", e)
        faces = []
          


    #Enter inside dictionary of faces detected.
    for face in faces:
        #Extract width, height, x, y and ensure it is inside frame
        x, y, w, h = face['box']
        x = max(0, x)
        y = max(0, y)
        x2 = min(frame.shape[1], x + w)
        y2 = min(frame.shape[0], y + h)

        face_region = rgb_frame[y:y2, x:x2]
        if face_region.size == 0:
            continue
        

        #Resize face region to 160x160 for faceNet
        face_resized = cv2.resize(face_region, (160, 160))
        #Expand dimensions for Deep Learning
        face_array = np.expand_dims(face_resized, axis=0)
        #Convert to 1D Array
        embedding = embedder.embeddings(face_array)[0]


        #Initialize name as unknown and minDistance as infinity
        name = "Unknown"
        min_distance = float("inf")

        # Compare with known faces i.e.
        #Traverse through known faces and find the one with the closest embedding to the current face.
        '''
        known_faces looks like
        {
         "Shiv":  [0.12, -0.44, 1.23, ..., 0.87],
         "Rahul": [0.33,  0.91, -0.55, ..., 1.02]
         }
        
        '''
        for known_name, known_embedding in known_faces.items():
            
            distance = cosine(known_embedding, embedding)

            if distance < min_distance:
                min_distance = distance
                name = known_name

        # Recognition threshold
        if min_distance > 0.5:
            name = "Unknown"
        else:
            if name not in attendance:
                attendance.add(name)

                current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                with open(file_name, mode='a', newline='') as file:
                    writer = csv.writer(file)
                    writer.writerow([name, current_time])

                print(f"{name} marked present at {current_time}")

        #Put the name under the rectangle.
        cv2.rectangle(frame, (x, y), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, name, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 255, 0), 2)
    
    #Show the frame in a window.
    cv2.imshow("Attendance System", frame)

    key = cv2.waitKey(1) & 0xFF

    # Press 's' to register face
    if key == ord('s'):
        if len(faces) == 1:
            person_name = input("Enter name: ")
            known_faces[person_name] = embedding

            with open(embeddings_file, "wb") as f:
                pickle.dump(known_faces, f)
                print(f"{person_name} registered")
        else:
            print("Make sure exactly one face is visible to register.")

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("\nAttendance List:")
for name in attendance:
    print(name)