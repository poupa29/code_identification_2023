import matplotlib.pyplot as plt
import matplotlib.animation as manim
import numpy as np
from TargetTracking import Track
import SpatialFilter as spatial
import receiverParams as params
import cv2 as cv
import time

if __name__ == "__main__":

    path = "/home/lecomte/Documents/famous_local_files/Famous2/"
    vis_tracks = np.full((120,160,3), 255, dtype=np.uint8)
    vis_events = np.full((480,640,3), 255, dtype=np.uint8)
    cv.namedWindow("Tracks", cv.WINDOW_NORMAL)
    cv.namedWindow("Events", cv.WINDOW_NORMAL)

    while True :
        vis_tracks.fill(255)
        vis_events.fill(255)
        try :
            tracks = np.load(path + "tracks.npy", allow_pickle=True)
            for track in tracks :
                vis_tracks[int(track._position[0]/4),int(track._position[1]/4)] = [255-5*track._time_in_state, 255,60]
        except OSError as e :
            print(e)
        try :
            events = np.load(path + "events.npy")
            pos_idx = np.where(events[2] == 0)
            neg_idx = np.where(events[2] == 1)
            vis_events[events[1][pos_idx],
                                    events[0][pos_idx], :] = [100, 255, 100]
            vis_events[events[1][neg_idx],
                                    events[0][neg_idx], :]= [100, 100, 255]
        except OSError as e :
            print(e)
        except ValueError as e :
            print(e)
       
        cv.imshow("Events", vis_events)
        cv.imshow("Tracks",vis_tracks)
        cv.waitKey(2)


