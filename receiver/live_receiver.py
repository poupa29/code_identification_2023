import struct
#from dv import NetworkFrameInput, NetworkEventInput, Control
import dv_processing as dv
import numpy as np
import time
from numpysocket import NumpySocket
import receiver_aedat as receiver
import receiverParams as params
import errno
#from metavision_core.event_io import EventsIterator, raw_reader

from datetime import timedelta

""" def configure_prophesee() :
    #TODO biases have to be adjusted for each camera
    device = raw_reader.initiate_device(path='')
    device.get_i_ll_biases().set("bias_fo", 55)
    device.get_i_ll_biases().set("bias_hpf", 120)
    device.get_i_ll_biases().set("bias_diff_off", 45)
    device.get_i_ll_biases().set("bias_diff_on", 115)
    device.get_i_ll_biases().set("bias_refr", 40)
    device.get_i_erc().set_cd_event_rate(1000000)
    device.get_i_erc().enable(True)
    print(device.get_i_ll_biases().get_all_biases())
    return EventsIterator.from_device(device=device, delta_t=round(params.sampling_period*1e6))
 """
def configure_inivation(camera) :
    sensitivity = dv.io.CameraCapture.BiasSensitivity(0)
    #efps = dv.io.CameraCapture.InputBase.DVXeFPS(8)
    camera.setDVSBiasSensitivity(sensitivity) # Configure event sensitivity.
    #camera.setDVSGlobalHold(True) # Configure global hold setting, default=true.
    #camera.setDVXplorerGlobalReset(False) # Configure global reset setting, default=false.
    #camera.setDVXplorerEFPS(efps) # Configure event-frame readouts per second.

def write_data(event_array, tracks,path = "/home/lecomte/Documents/famous_local_files/Famous2/") :
    t0 = time.time()
    np.save(path + "events.npy",event_array)
    np.save(path + "tracks.npy",tracks)
    if time.time() - t0 > 0.01 : #debugging
            print("saved in ", time.time() - t0)
            print("number of events : ", len(event_array[0]))

    
if __name__ == '__main__' : 

    hostname = "9.241.153.4"
    port = 55555
    socket = NumpySocket()
    socket.connect((hostname,port))
    vis_events = np.full((480,640,3), 255, dtype=np.uint8)
    valid = []
    tracks = []
    last_event_ts = 0
    t = 0
    tracking_time, clustering_time, labelling_time = 0, 0, 0
    wrong_tracks = 0 #count the number of wrong identification, meaning that a recognized track has a wrong sequence at a given update
    displaying = True #True if we are displaying live visualization, False if we are saving a video

    def iterate_inivation(events: dv.EventStore) :
        global tracks, valid, wrong_tracks, t
        global tracking_time, clustering_time, labelling_time
        coordinates = events.coordinates()
        event_array = [coordinates[:,0]//params.resolution_factor+1, coordinates[:,1]//params.resolution_factor+1, events.polarities()]
        tracks, t, wrong_tracks, valid, bottleneck = receiver.process_event_frame(event_array, params.sampling_period, t, tracks, wrong_tracks, valid, localized_events=localized_events)
        clustering_time += sum(bottleneck[0])
        labelling_time += bottleneck[0][1]
        tracking_time += bottleneck[1]

    def socket_send(events: dv.EventStore) :
        global socket, vis_events
        vis_events.fill(0)
        pos_idx = np.where(events.polarities() == 0)
        neg_idx = np.where(events.polarities() == 1)
        coordinates = events.coordinates()
        vis_events[np.transpose(coordinates[pos_idx])[1], np.transpose(coordinates[pos_idx])[0],:] = [255, 65, 185]
        vis_events[np.transpose(coordinates[neg_idx])[1], np.transpose(coordinates[neg_idx])[0], :]= [255, 255, 255]
        print("sending ", len(coordinates), "events/s")
        try:
            socket.sendall(vis_events)
        except IOError as e:
            if e.errno == errno.EPIPE:
                print("Broken Pipe")
                pass
        

    flow_idx  = -1 
    display_rate = 0.1
    simframes =[]
    poses = []
    last_frame_ts = 0 


    try :

        start_time = time.time()
        capture = dv.io.CameraCapture()
        slicer = dv.EventStreamSlicer()
        configure_inivation(capture)

        localized_events = np.zeros((capture.getEventResolution()[0]//params.resolution_factor+1,capture.getEventResolution()[1]//params.resolution_factor+1, 2))
        slicer.doEveryTimeInterval(timedelta(milliseconds=1e3*params.sampling_period),iterate_inivation)
        slicer.doEveryTimeInterval(timedelta(milliseconds=100),socket_send)
        print("Start decoding")
        while capture.isRunning() :
            
            
            events = capture.getNextEventBatch()

            if events is not None :
                slicer.accept(events)

    except (struct.error, KeyboardInterrupt) as e :
        if e == KeyboardInterrupt :
            print("Interrupted")
        if e == struct.error :
            print("End of stream")

    #except struct.error :
        
    validity_ratios, ctime, erate, bar, mar = receiver.summary(wrong_tracks, valid, True, time.time()-start_time, t, tracking_time=tracking_time, clustering_time=clustering_time)




