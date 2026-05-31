# import threading
from datetime import timedelta
#from multiprocessing import Process
from torch import multiprocessing as tmp
import dv_processing as dv
import numpy as np
from time import time, process_time
import receiverParams as params
import SpatialFilter as spatial
import TargetTracking as tracking
from utils.dv_events_utils import np_to_eventStore

import os
import signal

class IdentificationProcess(tmp.Process):
    """
    Thread updating the tracks using the events (constant time interval) from the main thread and the optical flow.
    """
    def __init__(self, main_process):
        super(IdentificationProcess, self).__init__()
        self.parent = main_process
        self.tracks = []
        self.valid = []
        self.wrong_tracks = 0 # TODO come up with new system for BAR/MAR
        self.tracking_time = 0
        self.clustering_time = 0
        self.locating_time = 0
        self.labelling_time = 0
        self.localized_events = np.zeros((self.parent.resolution[0]//params.resolution_factor+1,self.parent.resolution[1]//params.resolution_factor+1, 2))
        # self.flow = [] #TODO check flow/id thread synchronisation
        self.curr_flow = (np.zeros((48, 64, 2)), 0)
        self.start_time = process_time()
        self.t = 0

        # # Sendin pipe connection to Visualization process
        # self.vis_send_conn = vis_send_conn
        #getting identification parameters
        self.labelling = getattr(spatial,params.labelling)
        self.matching = getattr(tracking,params.matching)
        self.single_sequence = []


    
    def identification(self, events: dv.EventStore) :
            
        # print("EVENT ARRAY: ", event_array)
        # self.tracks, self.t, self.wrong_tracks, \
        #         self.valid, bottleneck = receiver.process_event_frame_decoupled(event_array, params.sampling_period, self.t, self.tracks, \
        #                                                                                                 self.wrong_tracks, self.valid, self.localized_events, self.flow)
        # self.tracks, self.t, self.wrong_tracks, \
        # self.valid, bottleneck = receiver.process_event_frame_decoupled(event_array, params.sampling_period, self.t, self.tracks, \
        # 

        if len(events) :
            # Update flow if needed
            # print("Non-empty events: ", self.curr_flow)
            event_array = [np.array(events[1])//params.resolution_factor+1, np.array(events[2])//params.resolution_factor+1, 1-np.array(events[3])]
        else :
            event_array = [np.array(()) for i in range(3)]
        
        if self.parent.flow_queue.qsize() > 0 and self.t > self.curr_flow[1]:
            # print("£££££££££ NEW FLOW ADDED £££££££££")
            self.curr_flow = self.parent.flow_queue.get() 
        # else:
        #     print("SAME FLOW USED!!!!!!!!!!!!!!!!!!!!!!!!")
        # if self.parent.flow_queue.qsize() > 0:
        #     print("READY FLOWS: ", self.parent.flow_queue.qsize())
        #     flow = self.parent.flow_queue.get()[0]
        bottleneck = self.process_event_frame_decoupled(event_array) #, self.curr_flow[0]) 

        if self.valid :
            self.single_sequence.append(1-self.valid[0][0]._sequence[-1])
        else :
            self.single_sequence.append(-1)


        # print("Adding tracks and flow to vis packts queue...")
        # TODO: events passed sometimes are empty -- wrong place of passing the events
        # self.parent.vis_packets_queue.put_nowait((self.tracks, self.curr_flow[0]))
        # print("ADDED to vis!")    
        # else:
        #     flow = np.array([])
        #     self.tracks, self.wrong_tracks, \
        #                 self.valid, bottleneck = receiver.process_event_frame_decoupled(event_array, self.t, self.tracks, \
        #                                     self.wrong_tracks, self.valid, self.localized_events, [])
        self.clustering_time += sum(bottleneck[0])
        self.locating_time += bottleneck[0][1]
        self.labelling_time += bottleneck[0][2]
        self.tracking_time += bottleneck[1]                                                                                                                                                                                          
        self.t += params.sampling_period

        if self.t%1 <= params.sampling_period :
            print("===============================================================================================")
            self.summary()
            print("===============================================================================================")

    def summary(self, live = True, loading_time = 0, erate = 0, write = False) :
         ### PRINTING RESULTS AND SAVING CONFIGURATION AND RESULTS INTO A CSV 
        print(write)
        total_time = self.clustering_time+self.tracking_time

        
        print("Clustering used : " + params.labelling)
        print("Tracking used : " + params.trackingwindow)
        print("Matching used : " + params.matching)
        print("clustering time : ", self.clustering_time)
        print("tracking time : ", self.tracking_time)
        print("locating time : ", self.locating_time)
        print("labelling time : ", self.labelling_time)
        print("processed time : ", self.t)
        print("computation time : ", total_time)
        print("Real time ratio : ", self.t/total_time)
        if not live :
            print("Event rate (offline only) : ", erate)
        validity_ratios = {"Average" : 0}
        total_score = 0
        mar, bar = 0, 0

        for valid_duration in self.valid :
            '''
            Loop to display which emitters where identified and when.
            After the identification, we are recovering all the tracks that were once valid to gather them by emitters
            them a dict is created with emitters as keys and a list of timestamp tuples (beginning and end of identification)
            as arguments.
            '''
            emitter = valid_duration[0]._name
            validity_ratio = round(100*(valid_duration[1] - valid_duration[2])/self.t,3)

            start, end = round((valid_duration[2]),3), round((valid_duration[1]),3)
            validity_ratio = 100*(end - start)/self.t

            if not(emitter in validity_ratios.keys()) :
                validity_ratios[emitter] = [validity_ratio, valid_duration[3], [(start, end)]]
            else :
                validity_ratios[emitter][0] += validity_ratio
                validity_ratios[emitter][1] += valid_duration[3]
                validity_ratios[emitter][2].append((start, end))
            total_score += validity_ratio

        if len(self.valid) :
            average = total_score/(len(validity_ratios)-1)
            validity_ratios["Average"] = average
            bar = 100 * (params.frequency*total_score*self.t/100 - self.wrong_tracks) / (params.frequency*total_score*self.t/100)
            print("Bit accuracy rate : ", bar, "%")

        for valid_emitter in validity_ratios :
            print("\n", valid_emitter," : ", end ="")
            if valid_emitter != "Average" :
                for (start,end) in validity_ratios[valid_emitter][2] :
                    print("valid from " + str(start) + " to " + str(end) + " | ", end="")
                print(validity_ratios[valid_emitter][0])
                print("# of correct payloads: ",validity_ratios[valid_emitter][1])#number of correct payload
                new_mar = 10e3*validity_ratios[valid_emitter][1]/round(self.t*validity_ratios[valid_emitter][0]/(params.period*11))
                print("Message accuracy rate : ", new_mar, "%")
                
                if new_mar > mar and valid_emitter==32: #TODO why do I have a new_mar>mar condition ? 
                    mar = new_mar
            else :
                print(validity_ratios[valid_emitter])

        print("MAR Value : ", mar)
        if write and mar > 0 :
                np.save("ground_truth_test.npy",np.array(self.single_sequence))
                path_csv = './results_drone.csv'
                print("Writting results in ", path_csv)
                row = {var : eval(var) for var in globals() if var in ['min_size','min_shape_ratio', 'frequency']}
                row['file'] = name
                row['date']   = strftime("%a %d %b", gmtime())
                row['average valid time ratio'] = validity_ratios[42][0]
                row['number of valid tracks']   = len(validity_ratios) - 1
                row['real time ratio']  = r #realtime/computationtime
                row['event rate'] = erate
                row['bar'] = bar
                row['mar'] = mar
                with open(path_csv, 'a+', newline='') as csvfile:
                        fieldnames = row.keys()
                        #print(fieldnames)
                        samplewriter = csv.DictWriter(csvfile, fieldnames = fieldnames)
                        #samplewriter.writeheader()
                        samplewriter.writerow(row)
                        #print(len(row.keys()))
        #getting identification parameters
    
    def log_valid(self) :
        for track in self.tracks :
            '''
            Registering the valid tracks to measure performances
            '''

            valid_tracks = [val[0] for val in self.valid]

            if track._valid and track._time_in_state == 0 : 
                if not(track in valid_tracks) :
                        self.valid.append([track, self.t, self.t,0]) #traking which tracks were valid, the last, the first update time and the number of correct messages (total payload) sent
                else :
                    i = valid_tracks.index(track) 
                    self.valid[i][1] = self.t
                    self.valid[i][3] = track._correct_payload

            if track._name != None :
                if track._wrong and track._name == 42 : #For now we only consider the 42 emitter
                        self.wrong_tracks += 1 
    
    def find_targets(self,event_array) :
            
        targets, active_pixels, times = self.labelling(event_array, self.localized_events)
        self.parent.vis_packets_queue.put_nowait((self.tracks, self.curr_flow[0], np.nonzero(self.localized_events)))
        self.localized_events.fill(0)
        return targets, times
    
    def process_event_frame(self,event_array, flow=[]) :
        '''
        identification script using the events captured by the dvs plugin. It modifies the tracks kept in memory and displayed, the number
        of recognized tracks which have a wrong sequence at this call, and increment the simulation time using the event array timestamp.
        '''

        #Computing the simulation time by adding event frame timestamps differences
        
        bottleneck = []
        ### FILTERING STEP ###    
        if params.sparse_tracking : #sparse_tracking

            if params.tracking_period - (self.t%params.tracking_period) < 11*params.period : 
                self.localized_events[event_array[0], event_array[1], event_array[2]] += 1

            if self.t%params.tracking_period < params.sampling_period :
                targets, times = self.find_targets(event_array)

            else :
                #print("updating")
                #targets, times = spatial.region_update(localized_events, tracks, event_array)
                targets, times = spatial.region_update_unlocalized(self.tracks, event_array)

        else : 
            targets, active_pixels, times= self.labelling(event_array, self.localized_events)
            self.localized_events.fill(0)
        #print("#####TARGETS##### : ", len(targets))
        bottleneck.append(times)
        ### TRACKING AND SEQUENCING STEP ###

        stamp = time()

        self.tracks = self.matching(targets, self.tracks, self.valid, flow)

        bottleneck.append(time() - stamp)
        
        self.log_valid()
                        
        return bottleneck

    def process_event_frame_decoupled(self,event_array, flow=[]) :
        '''
        This function is similar to process_event_frame, but no overall track/target association is done at every iteration, thus no kalman filter update
        and bipartite matching. Those steps only occurs with the overall clustering of events.
        '''

        #Computing the simulation time by adding event frame timestamps differences
        bottleneck = []
        optical_flow = []
        ### FILTERING STEP ###    
        if params.sparse_tracking : #sparse_tracking

            if params.tracking_period - (self.t%params.tracking_period) < 11*params.period : 
                if len(event_array[0]):
                    self.localized_events[event_array[0], event_array[1], event_array[2]] += 1
          
            if self.t%params.tracking_period < params.sampling_period :

                targets, times = self.find_targets(event_array)
                ### TRACKING AND SEQUENCING STEP ###
                bottleneck.append(times)
                stamp = time()

                self.tracks = self.matching(targets, self.tracks, self.valid, optical_flow)
                bottleneck.append(time() - stamp)
            
            else :

                self.tracks, times = spatial.region_update_unlocalized_decoupled(self.tracks, event_array)
                bottleneck.append(times)

                ### SEQUENCING STEP ###

                stamp = time()
                bottleneck.append(time() - stamp)

        else : 
            print("Only use process_event_frame_decoupled if sparse tracking is enabled !")
            exit()
        
        self.log_valid()
                        
        return bottleneck
    
    def give_time(self) :
        print("ID time : ", process_time() - self.start_time)

    def run(self) :
        # TODO self.parent should be checked
        try :
            print("IDENTIFICATION RUNNING")
            while True:
                
                np_events = self.parent.id_events_queue.get(block=True)
                events = list(zip(*np_events))
                self.identification(events)

        except KeyboardInterrupt :
            print("Child Terminate ID")
            #os.kill(os.getppid(), signal.SIGTERM)
            print("KeyBoard Interrupted")
            self.parent.finish()