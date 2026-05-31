from torch import multiprocessing as tmp
import dv_processing as dv
import numpy as np
from time import process_time, sleep
import cv2
from multiprocessing import Process

from numpysocket import NumpySocket

class VisualisationProcess(tmp.Process):
    """
    Thread communicating with remote computer for visualization purpose. It sends the latest events, tracks and optical flow coming from other threads.
    """
    def __init__(self, main_process):
        super(VisualisationProcess, self).__init__()
        self.parent = main_process
        self.hostname = "10.42.0.1" #To change depending on the WiFi hotspot
        #Raspberry pi IBM wifi "9.241.153.4"
        #UP² famous wifi from Jules "10.42.0.1"


        # Initiate the server, needs stream definition to initiate
        # stream = dv.io.Stream.EventStream(0, "events", "TEST_DATA", self.parent.resolution)
        # self.server = dv.io.NetworkWriter("9.241.156.93", 10101, stream)
        
        self.port = 55555
        self.device = "cpu"
        self.socket = NumpySocket()
        self.flow_events = []
        self.id_events = main_process.vis_events_queue
        self.flow = []
        self.tracks = main_process.tracks_queue
        self.start_time = process_time()
        try :
            self.socket.settimeout(3)
            print("Connecting to the visualization server...")
            self.socket.connect((self.hostname, self.port))
            self.connected = True
        except ConnectionRefusedError :
            print("No remote server found, visualisation is disabled for this run!")
            self.connected = False
        except OSError :
            print("No remote server found, visualisation is disabled for this run!")
            self.connected = False
    
    def give_time(self) :
        print("visualization process time : ", process_time() - self.start_time)

    def run(self):
        if self.connected :
            count = 0
            while True: #self.parent.is_alive() :

                try:
                    tracks, flow, events = self.parent.vis_packets_queue.get(block=True)
                    tracks_npy = np.array(tracks, dtype = object)
                    events_id_npy = np.array(events, dtype = object)
                    packet = np.array((tracks_npy, flow.flatten(), events_id_npy), dtype = object)
                    self.socket.sendall(packet)
                    count+=1
                    
                    # if item is None:
                    #     break
                    # if len(self.id_events) :
                        
                    #     start_time = time.time()
                    #     tracks_npy = np.array(self.tracks, dtype = object)
                    #     packet = np.array((tracks_npy, self.id_events), dtype = object)
                        
                    #     if len(self.flow) :
                    #         # self.server.writeEvents(self.flow_events)
                    #         events_flow_npy = np.array(self.flow_events, dtype = object)
                    #         packet = np.array((self.flow.flatten(), events_flow_npy, packet), dtype=object)
                    #         self.flow = []
                    #         print("sending flow")
                    #     self.socket.sendall(packet)
                        

                    #     #print("Preparation visualisation packet time: ", time.time() - start_time)
                    #     self.id_events= []
                        # time.sleep(0.2)

                except BrokenPipeError as e:
                    print("Broken Pipe")
                    print("visualization process time : ", process_time() - self.start_time)
                    self.parent.finish()
                    break

                sleep(0.001)
