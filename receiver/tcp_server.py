from dataloader.encodings import events_to_channels
from utils.real_time_utils import event_counts_to_image, flow_to_arrow_image
import receiverParams as params
import TargetTracking
from numpysocket import NumpySocket
import numpy as np
import cv2 as cv
import torch
import time

def vis_tracks(image, tracks) :

    count = 0
    names = []
    # print(len(tracks), " track(s) received!")
    for track in tracks :
        asset = track._name
        if asset : #and asset not in names : #not displaying several tracks with the same ID
            
            names.append(asset)
            
            if track._valid == None :
                c = (255,255,0)
            elif track._valid :
                c = (255,255,255)
            else :
                c = (0,0,255)

            cv.rectangle(image, (int(track._filter.x[0])-2, int(track._filter.x[1])-2), \
                                (int(track._filter.x[0])+2, int(track._filter.x[1])+2), c, -1) 
            cv.rectangle(image, (int(track._filter.x[0]), int(track._filter.x[1])+12//params.resolution_factor), \
                                (int(track._filter.x[0])+70//params.resolution_factor, int(track._filter.x[1])-1), (0,0,0), -1)  
            cv.putText(image,"Asset: " + str(asset), \
                org = (int(track._filter.x[0]), int(track._filter.x[1])+15), \
                    fontFace = cv.FONT_HERSHEY_PLAIN, fontScale = 1, color = c)
            count+=1
    return image

if __name__ == "__main__":

    prediction_size = (48, 64)
    interpolation_method = "nearest"  # 'nearest','linear','bilinear','bicubic','trilinear','area','nearest-exact'
    window_side = 900
    sensor_size = [480, 640]
    device = "cpu"
    hostname = "10.42.0.1" #To change depending on the WiFi hotspot
    #"9.241.153.4" RPi IBM
    #"10.42.0.1" UP² Jules Laptop

    port = 55555
    dense = False
    t_flow = 0
    t_id = 0

    resolution_factor = (sensor_size[0]/ prediction_size[0], sensor_size[1]/prediction_size[1])
    #tracks_vis = np.full((128,128,3), 255, dtype=np.uint8)
    tracks, flow = [], np.zeros((128,128,2))
    id_image = np.zeros((481//params.resolution_factor+1,641//params.resolution_factor+1,3), dtype=np.uint8)
    flow_image = np.zeros((481//params.resolution_factor+1,641//params.resolution_factor+1,3), dtype=np.uint8)

    #cv.namedWindow("Flow", cv.WINDOW_NORMAL)
    #cv.resizeWindow("Flow", sensor_size[1], sensor_size[0])
    cv.namedWindow("Tracks", cv.WINDOW_NORMAL)
    cv.resizeWindow("Tracks", sensor_size[1], sensor_size[0])
    cv.waitKey(50)

    with NumpySocket() as s :
        s.bind((hostname, port)) 
        s.listen()
        conn, addr = s.accept()
        with conn:
            while True :
                try :
                    tracks, flow = [], []
                    packet = conn.recv()
                    if len(packet.shape) == 0:
                        print("Empty packet")
                        pass

                    start_time = time.time()
                    tracks, flow, events = packet
                    
                    # TODO: fix visualization images

                    # plot flow ->
                    flow_npy = flow.reshape((prediction_size[0],prediction_size[1],2)).astype(np.float32)
                    # print(flow_npy.shape)
                    
                    t_id += 0.1
                    # cv.putText(event_image,"Time (s): " + str(t_id)[:4], \
                    #                             org = (230, 15 ), fontFace = cv.FONT_HERSHEY_PLAIN, fontScale = 1, color = (255, 255, 255))

                    if len(events) :
                        id_image[events[1].astype(int), events[0].astype(int), 1 + events[2].astype(int)] = 255
                    #cv.imshow("Flow", event_image)


                    # plot tracks
                    if len(tracks) : 
                        id_image = vis_tracks(id_image, tracks)
                    
                    cv.putText(id_image,"Time (s): " + str(t_id)[:4], \
                                                org = (230//params.resolution_factor, 15), fontFace = cv.FONT_HERSHEY_PLAIN, fontScale = 1, color = (255, 255, 255))
                   
                    event_image = flow_to_arrow_image(flow_npy, id_image, resolution_factor)
                    cv.imshow("Tracks", event_image)
                    id_image.fill(0)
                    # print("Visualisation time: ", time.time() - start_time)
                    cv.waitKey(10)

                    # cv.imshow("Estimated Flow", flow_npy)


                    # flow_npy = flow.reshape((prediction_size[0],prediction_size[1],2)).astype(np.float32)
                    # cv.imshow("Estimated Flow", flow_npy)
                    # if len(tracks) : 
                    #     id_image = vis_tracks(id_image, tracks)
                    # cv.imshow("Tracks", id_image)
                    # id_image.fill(0)



                    # if len(packet) == 2 :
                    #     tracks, events = packet

                    # else : 
                    #     flow, (xs, ys, ps, config), id_packet = packet[0], packet[1], packet[2]
                    #     tracks, events = id_packet

                    #     print((flow.shape))
                    #     flow_npy = flow.reshape((prediction_size[0],prediction_size[1],2)).astype(np.float32)
                    #     print(0)
                    #     xs = torch.from_numpy(xs.astype(np.float32))
                    #     print(1)
                    #     ys = torch.from_numpy(ys.astype(np.float32))
                    #     print(2)
                    #     ps = torch.from_numpy(ps.astype(np.float32)) * 2 - 1
                    #     print(3)
                    #     print("Converted events")

                    #     """ 
                    #     event_mask = create_mask_encoding(ys, xs, ps, config)
                    #     if sensor_size != (128, 128):
                    #         flow = torch.nn.functional.interpolate(input=flow, size=[sensor_size[0], sensor_size[1]])
                    #     flow *= event_mask.to(device) 
                    #     """

                    #     #cv.imshow("Estimated Flow", flow_npy)

                    #     count_encoding = events_to_channels(xs,ys, ps, sensor_size)
                    #     event_count = count_encoding.unsqueeze(dim=0).detach()
                    #     print("event_count")
                    #     #if sensor_size != (128, 128):
                    #     #    event_count = torch.nn.functional.interpolate(input=event_count, size=[128, 128], mode=interpolation_method)
                    #     events_npy = event_count.cpu().numpy().transpose(0, 2, 3, 1).reshape((480, 640, -1))
                    #     event_image = event_counts_to_image(events_npy)
                    #     event_image = flow_to_arrow_image(flow_npy, event_image, resolution_factor)

                    #     cv.imshow("Flow", event_image)

                    # assert len(events[1]) == len(events[0]) and len(events[2]==len(events[1]))

                    # id_image[events[1], events[0], 1 + events[2]] = 255
                    # if len(tracks) : 
                    #     id_image = vis_tracks(id_image, tracks)
                    # t_id += 0.1
                    # cv.putText(id_image,"Time (s): " + str(t_id)[:4], \
                    #                             org = (230, 15 ), fontFace = cv.FONT_HERSHEY_PLAIN, fontScale = 1, color = (255, 255, 255))
                    # cv.imshow("Tracks", id_image)
                    # id_image.fill(0)
                    # #print("Visualisation time: ", time.time() - start_time)
                    # cv.waitKey(200)

                except ValueError :
                    print(ValueError)
                    exit()
                except Exception as e :
                    print(e)
                    exit()
