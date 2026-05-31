'''
Configuration file
'''

import numpy as np
import csv
from time import strftime, gmtime

#if we cannot retrieve camera's dimensions
default_height     = 720
default_width      = 1280

#Emitter parameters

#Translation vectors for simulation only

#TO DO : check the computation, a better way to do them would be using quaternions
#worker_phi = np.arctan(worker_translation[1]/worker_translation[0])
#worker_dist = np.sqrt(worker_translation[1]**2 + worker_translation[0]**2)

#pack_phi = np.arctan(pack_translation[1]/pack_translation[0])
#pack_dist = np.sqrt(pack_translation[1]**2 + pack_translation[0]**2)

start_code        = [1,1,1,0]

#6 bits to be more reliable, with id numbers that don't have the start code as a sequence
identification    = {32 : "worker_0_emitter", 5 : "pack_0_emitter", 37 : "worker_1_emitter", 2: "inverted_32", \
                        45 : "worker_3_emitter", 53 : "worker_4_emitter", 41 : "worker_2_emitter", 42 : "test_payload", \
                                12 : "pack_1_emitter",18 :  "pack_2_emitter", 22 : "pack_3_emitter", 27 : "pack_4_emitter"}

#Corresponding sequences : 
#11101000001;11100001010;11101001011;
#11101011010;11101101111;11101010011;11101010101;
#11100011000;11100101011;11100101101;11100110110;

frequency               = 1000
period                  = 1/frequency
sequence_lenght         = 11
period_error            = period/4 #TODO Choose relevant value
sampling_period         = 1/(frequency) #time resolution for event arrays
sparse_tracking         = True
tracking_period         = 0.1

#Spatial Filtering parameters

resolution_factor = 1 #for clustering, we first take a smaller time and space resolution
min_size          = 5 // resolution_factor
max_size          = 600 #TODO compute with corresponding size, to be able to spot an emitter from 10m to 300m, horizontal field of view 1,8.
min_shape_ratio   = 0.1

labelling = "region_labelling_dbscan"

#Tracking parameters

#The window maximum dimension for tracking. TODO find how the window should evolve
vertical_shift   = 6
horizontal_shift = 8
confidence_max   = 20 #The confidence is decreasing if the track is not associated to a new target or if the sequence is not valid
confidence_start = confidence_max/2
time_out         = 6*period #time (in second) to keep a non updated track until erasing it

#first basic model with the optical flow, can also work with
#track translation vector

phi              = np.pi/6 #the tolerance angle of the tracking area with respect to the optical flow axis
beta             = 1.2     #the median coefficent of the tracking triangle, to be mutliplied by the optical flow value.

rectangle_size   = 1    #used for isInOrientedWindow, to keep only the tracking rectangle part towards the optical flow's direction
trackingwindow   = "isInWindow"
matching         = "targets_tracking_assigning"

#Kalman filter parameters

pos_noise        = 1
vel_noise        = 4
process_noise    = 1
process_init     = 100

def save_config(validity_ratios, name, erate, bar, mar, r = 0) :
        '''
        This funcion saves the configuration and results of one execution of the script
        in a .csv file. It is only call when no video are saved or displayed.
        '''
        if mar > 0 :
                row = {var : eval(var) for var in globals() if var in ['min_size','min_shape_ratio', 'frequency']}
                row['file'] = name
                row['date']   = strftime("%a %d %b", gmtime())
                row['average valid time ratio'] = validity_ratios[42][0]
                row['number of valid tracks']   = len(validity_ratios) - 1
                row['real time ratio']  = r #realtime/computationtime
                row['event rate'] = erate
                row['bar'] = bar
                row['mar'] = mar
                with open('./results_paperICIP.csv', 'a+', newline='') as csvfile:
                        fieldnames = row.keys()
                        #print(fieldnames)
                        samplewriter = csv.DictWriter(csvfile, fieldnames = fieldnames)
                        #samplewriter.writeheader()
                        samplewriter.writerow(row)
                        #print(len(row.keys()))
