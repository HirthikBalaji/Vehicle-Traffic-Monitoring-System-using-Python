import cv2
import torch
import numpy as np
import time
from scipy.spatial import distance as dist
from collections import OrderedDict
import cv2
import torch
from ultralytics import YOLO
import time

# --- 1. CONFIGURATION ---
# --- !!! IMPORTANT: CALIBRATION REQUIRED !!! ---
# Measure a known distance in your video frame (e.g., a 3-meter lane line)
# and enter its length in pixels here.
# Example: if a 3-meter line is 150 pixels long, then PIXELS_PER_METER = 150 / 3 = 50
PIXELS_PER_METER = 50.0  # <-- YOU MUST CHANGE THIS VALUE

# Position of the virtual counting line (as a fraction of image height, e.g., 0.5 for middle)
LINE_Y_POS_RATIO = 0.6

# COCO class IDs for vehicles we want to detect
# 2: car, 3: motorcycle, 5: bus, 7: truck
VEHICLE_CLASS_IDS = [2, 3, 5, 7]

# --- 2. CENTROID TRACKER CLASS ---
class CentroidTracker:
    def __init__(self, maxDisappeared=50):
        self.nextObjectID = 0
        self.objects = OrderedDict()  # Stores objectID -> centroid
        self.disappeared = OrderedDict() # Stores objectID -> frames disappeared
        self.maxDisappeared = maxDisappeared

    def register(self, centroid):
        self.objects[self.nextObjectID] = centroid
        self.disappeared[self.nextObjectID] = 0
        self.nextObjectID += 1

    def deregister(self, objectID):
        del self.objects[objectID]
        del self.disappeared[objectID]

    def update(self, rects):
        if len(rects) == 0:
            # Mark all existing objects as disappeared
            for objectID in list(self.disappeared.keys()):
                self.disappeared[objectID] += 1
                if self.disappeared[objectID] > self.maxDisappeared:
                    self.deregister(objectID)
            return self.objects

        # Compute the centroids of the input rectangles
        inputCentroids = np.zeros((len(rects), 2), dtype="int")
        for (i, (startX, startY, endX, endY)) in enumerate(rects):
            cX = int((startX + endX) / 2.0)
            cY = int((startY + endY) / 2.0)
            inputCentroids[i] = (cX, cY)

        # If we are currently not tracking any objects, register them
        if len(self.objects) == 0:
            for i in range(len(inputCentroids)):
                self.register(inputCentroids[i])
        else:
            # Grab the set of object IDs and corresponding centroids
            objectIDs = list(self.objects.keys())
            objectCentroids = list(self.objects.values())

            # Compute the distance between each pair of object centroids and input centroids
            D = dist.cdist(np.array(objectCentroids), inputCentroids)

            # Find the smallest value in each row and sort by row index
            rows = D.min(axis=1).argsort()
            # Find the smallest value in each column and sort by column index
            cols = D.argmin(axis=1)[rows]

            # Keep track of which rows and column indexes we have already examined
            usedRowIdxs = set()
            usedColIdxs = set()

            # Loop over the combination of (row, column) index tuples
            for (row, col) in zip(rows, cols):
                if row in usedRowIdxs or col in usedColIdxs:
                    continue
                # If the distance is greater than a threshold, do not associate them
                if D[row, col] > 50: # Threshold for centroid distance
                    continue

                # Grab the object ID for the current row, set its new centroid,
                # and reset the disappeared counter
                objectID = objectIDs[row]
                self.objects[objectID] = inputCentroids[col]
                self.disappeared[objectID] = 0
                usedRowIdxs.add(row)
                usedColIdxs.add(col)

            # Compute indexes we have NOT examined yet
            unusedRowIdxs = set(range(0, D.shape[0])).difference(usedRowIdxs)
            unusedColIdxs = set(range(0, D.shape[1])).difference(usedColIdxs)

            # If objects are more than or equal to inputs, mark some as disappeared
            if D.shape[0] >= D.shape[1]:
                for row in unusedRowIdxs:
                    objectID = objectIDs[row]
                    self.disappeared[objectID] += 1
                    if self.disappeared[objectID] > self.maxDisappeared:
                        self.deregister(objectID)
            
            # Otherwise, register new objects as potentially lost
            else:
                for col in unusedColIdxs:
                    self.register(inputCentroids[col])
        
        return self.objects

# --- 3. SETUP DEVICE AND MODEL ---
if torch.xpu.is_available():
    device = 'xpu'
    print(f"Using device: {device} ({torch.xpu.get_device_name(0)})")
else:
    device = 'cpu'
    print("Intel XPU not found. Using CPU. Performance will be slower.")

model = YOLO('yolov8n.pt')
model.to(device)
print("Model loaded and moved to device.")

# --- 4. SETUP VIDEO CAPTURE AND TRACKER ---
cap = cv2.VideoCapture('input.webm')
if not cap.isOpened():
    print("Error: Could not open video source.")
    exit()

# Get frame dimensions to set the line position
ret, frame = cap.read()
if not ret:
    exit()
frame_height = frame.shape[0]
LINE_Y_POS = int(frame_height * LINE_Y_POS_RATIO)

tracker = CentroidTracker(maxDisappeared=20)
total_count = 0
tracked_objects_state = {} # To store previous state for counting and speed

# --- FPS Calculation ---
fps_start_time = time.time()
fps_frame_count = 0
fps = 0

# --- 5. PROCESSING LOOP ---
while True:
    ret, frame = cap.read()
    if not ret:
        break

    current_frame_time = time.time()
    
    # Run inference
    results = model(frame, verbose=False)
    result = results[0]

    rects = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        if cls_id in VEHICLE_CLASS_IDS:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            rects.append((x1, y1, x2, y2))

    # Update our centroid tracker with the new bounding boxes
    objects = tracker.update(rects)

    # Store data for speed calculation
    current_frame_data = {}

    # Loop over the tracked objects
    for (objectID, centroid) in objects.items():
        # Draw both the ID and the centroid of the object on the frame
        text = f"ID {objectID}"
        cv2.putText(frame, text, (centroid[0] - 10, centroid[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.circle(frame, (centroid[0], centroid[1]), 4, (0, 255, 0), -1)

        # --- COUNTING LOGIC ---
        # Check if object was tracked in the previous frame
        if objectID in tracked_objects_state:
            prev_y = tracked_objects_state[objectID]['centroid'][1]
            current_y = centroid[1]

            # Check if the object crossed the line from top to bottom
            if prev_y < LINE_Y_POS and current_y >= LINE_Y_POS and not tracked_objects_state[objectID]['counted']:
                total_count += 1
                tracked_objects_state[objectID]['counted'] = True
            
            # Check if the object crossed the line from bottom to top
            elif prev_y > LINE_Y_POS and current_y <= LINE_Y_POS and not tracked_objects_state[objectID]['counted']:
                total_count += 1
                tracked_objects_state[objectID]['counted'] = True

        # --- SPEED ESTIMATION LOGIC ---
        if objectID in tracked_objects_state:
            prev_centroid = tracked_objects_state[objectID]['centroid']
            prev_time = tracked_objects_state[objectID]['time']
            
            # Calculate distance in pixels
            pixel_distance = dist.euclidean(centroid, prev_centroid)
            # Convert to meters
            meter_distance = pixel_distance / PIXELS_PER_METER
            # Calculate time delta
            time_delta = current_frame_time - prev_time
            
            if time_delta > 0:
                # Calculate speed in m/s and convert to km/h
                speed_ms = meter_distance / time_delta
                speed_kmh = speed_ms * 3.6
                # Display speed
                speed_text = f"{speed_kmh:.1f} km/h"
                cv2.putText(frame, speed_text, (centroid[0] - 40, centroid[1] + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

        # Store current state for the next iteration
        current_frame_data[objectID] = {
            'centroid': centroid,
            'time': current_frame_time,
            'counted': tracked_objects_state.get(objectID, {}).get('counted', False)
        }

    # Clean up state for objects that are no longer tracked
    tracked_object_ids = set(tracked_objects_state.keys())
    current_object_ids = set(objects.keys())
    disappeared_ids = tracked_object_ids - current_object_ids
    for id in disappeared_ids:
        del tracked_objects_state[id]

    # Update the state dictionary
    tracked_objects_state.update(current_frame_data)

    # --- DISPLAY OUTPUT ---
    # Draw the virtual line
    cv2.line(frame, (0, LINE_Y_POS), (frame.shape[1], LINE_Y_POS), (0, 0, 255), 2)
    
    # Calculate FPS
    fps_frame_count += 1
    if fps_frame_count >= 10:
        fps_end_time = time.time()
        fps = fps_frame_count / (fps_end_time - fps_start_time)
        fps_start_time = fps_end_time
        fps_frame_count = 0

    # Display counters and FPS
    cv2.putText(frame, f"Total Count: {total_count}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
    cv2.putText(frame, f"FPS: {int(fps)} on {device.upper()}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
    cv2.imshow("Advanced Traffic Monitoring", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- 6. CLEANUP ---
cap.release()
cv2.destroyAllWindows()