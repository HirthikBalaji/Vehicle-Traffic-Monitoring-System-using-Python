# Vehicle Traffic Monitoring System

A real-time vehicle detection, tracking, and traffic analysis system using YOLOv8 and computer vision techniques.

## Features

- **Real-time Vehicle Detection**: Detects multiple vehicle types (cars, motorcycles, buses, trucks) using YOLOv8
- **Object Tracking**: Centroid-based tracking system to maintain consistent object IDs across frames
- **Vehicle Counting**: Automatically counts vehicles crossing a virtual line in the video
- **Speed Estimation**: Calculates vehicle speed in km/h using pixel-to-meter calibration
- **FPS Monitoring**: Displays real-time performance metrics
- **GPU Acceleration**: Support for Intel XPU devices with fallback to CPU

## Prerequisites

- Python 3.8 or higher
- OpenCV (cv2)
- PyTorch with YOLOv8 support
- NumPy
- SciPy

## Installation

1. Clone or download the project files
2. Install required dependencies:
   ```bash
   pip install opencv-python torch torchvision ultralytics numpy scipy
   ```

3. Ensure you have the model and configuration files:
   - `yolov8n.pt` - YOLOv8 nano model weights
   - `coco.names` - COCO class names file
   - `input.webm` - Your input video file

## Configuration

Before running the system, you must calibrate the **PIXELS_PER_METER** parameter:

### Calibration Steps

1. Open your input video and identify a known reference distance (e.g., a 3-meter road lane marking)
2. Measure the length of that reference in pixels using image analysis tools
3. Calculate: `PIXELS_PER_METER = pixel_length / reference_distance_in_meters`
4. Update the configuration in `main.py`:
   ```python
   PIXELS_PER_METER = 50.0  # Adjust this value based on your calibration
   ```

### Other Configuration Options

- **LINE_Y_POS_RATIO**: Vertical position of the counting line as a fraction of image height (0.0-1.0)
  - Default: 0.6 (60% down from the top)
  - Adjust to change where vehicles are counted

- **VEHICLE_CLASS_IDS**: COCO class IDs to detect
  - 2: Car
  - 3: Motorcycle
  - 5: Bus
  - 7: Truck

## Usage

Run the application:
```bash
python main.py
```

### Controls

- **Q key**: Quit the application

### Output Display

The video window will show:
- **Vehicle IDs**: Green text labels for each tracked vehicle
- **Centroids**: Green dots marking the center of each vehicle
- **Speeds**: Yellow text showing estimated speed in km/h for each vehicle
- **Counting Line**: Red horizontal line where vehicles are counted
- **Total Count**: Running total of vehicles that crossed the line
- **FPS**: Current frames per second and processing device (CPU/XPU)

## System Architecture

### 1. CentroidTracker Class
Implements centroid-based object tracking using distance-based association:
- Assigns unique IDs to detected vehicles
- Associates detections across frames based on centroid proximity
- Handles object disappearance with configurable thresholds

### 2. Vehicle Detection
- Uses YOLOv8 nano model for efficient inference
- Filters results to include only vehicle class IDs
- Extracts bounding boxes for each detected vehicle

### 3. Vehicle Counting
- Monitors vehicle centroids crossing the virtual line
- Counts both top-to-bottom and bottom-to-top crossings
- Prevents double-counting of the same vehicle

### 4. Speed Estimation
- Tracks centroid position and time between frames
- Calculates Euclidean distance in pixels
- Converts to meters using calibration parameter
- Computes velocity and displays in km/h

## Performance Notes

- **GPU Acceleration**: Automatically uses Intel XPU if available, otherwise falls back to CPU
- **Model**: Uses YOLOv8 nano (yolov8n) for balance between accuracy and speed
- **Frame Rate**: Depends on video resolution, hardware, and number of vehicles in frame

## Troubleshooting

### Video not opening
- Ensure `input.webm` exists in the project directory
- Try using a different video format (`.mp4`, `.avi`)
- Update the video filename in `main.py`: `cv2.VideoCapture('your_video.mp4')`

### Inaccurate vehicle counting
- Verify the counting line position (LINE_Y_POS_RATIO)
- Ensure video resolution is suitable for the line placement
- Check centroid distance threshold (currently set to 50 pixels)

### Inaccurate speed measurements
- **Recalibrate PIXELS_PER_METER** - this is the most critical parameter
- Measure the reference distance more precisely
- Ensure the camera is mounted at a consistent height (not moving)

### Low FPS on CPU
- Consider using a GPU-enabled device
- Use a lower resolution video
- Try YOLOv8s (small) instead of YOLOv8n if you have sufficient hardware

## File Structure

```
Vehicle Traffic Monitoring System/
├── main.py              # Main application script
├── yolov8n.pt          # YOLOv8 nano model weights
├── coco.names          # COCO class names
├── input.webm          # Input video file
├── pyproject.toml      # Project configuration
└── README.md           # This file
```

## Future Enhancements

- Export counting and speed statistics to CSV/JSON
- Multi-lane support
- Direction-specific counting
- Region of Interest (ROI) configuration
- Vehicle classification by type
- Logging and analytics dashboard

## License

This project uses YOLOv8 from Ultralytics under the AGPL-3.0 license.

## References

- [YOLOv8 Documentation](https://github.com/ultralytics/ultralytics)
- [OpenCV Documentation](https://docs.opencv.org/)
- [PyTorch Documentation](https://pytorch.org/docs/)

## About the Author

**Hirthik Balaji**

This project is part of my portfolio showcasing real-time computer vision and deep learning applications. For more projects and contributions, visit my GitHub profile:

[![GitHub](https://img.shields.io/badge/GitHub-HirthikBalaji-181717?style=flat-square&logo=github)](https://github.com/HirthikBalaji/)
