import dv_processing as dv
import time
import cv2 as cv
from datetime import timedelta

# Open any camera
capture = dv.io.CameraCapture()
accumulator = dv.Accumulator(capture.getEventResolution())
slicer = dv.EventStreamSlicer()
visualizer = dv.visualization.EventVisualizer(capture.getEventResolution())

# Apply color scheme configuration, these values can be modified to taste
visualizer.setBackgroundColor(dv.visualization.colors.white())
visualizer.setPositiveColor(dv.visualization.colors.iniBlue())
visualizer.setNegativeColor(dv.visualization.colors.darkGrey())


cv.namedWindow("Preview", cv.WINDOW_NORMAL)

def display(events: dv.EventStore) :
    frame = visualizer.generateImage(events)
    cv.imshow("Preview", frame)
    cv.waitKey(2)

def configure_dvxplorer(camera) :
    sensitivity = dv.io.CameraCapture.BiasSensitivity(0)
    #efps = dv.io.CameraCapture.InputBase.DVXeFPS(8)
    camera.setDVSBiasSensitivity(sensitivity) # Configure event sensitivity.
    camera.setDVSGlobalHold(True) # Configure global hold setting, default=true.
    #camera.setDVXplorerGlobalReset(False) # Configure global reset setting, default=false.
    #camera.setDVXplorerEFPS(efps) # Configure event-frame readouts per second.

(x,y) = capture.getEventResolution()
configure_dvxplorer(capture)
print(f"* Events at ({x}x{y}) resolution")
slicer.doEveryTimeInterval(timedelta(milliseconds=200), display)

# Run the loop while camera is still connected
while capture.isRunning():
    # Read batch of events
    events = capture.getNextEventBatch()
    if events is not None :
        #print(events.rate())
        slicer.accept(events)
