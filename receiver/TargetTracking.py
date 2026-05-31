'''
This file handles tracks and is called for each event frame with tracks and targets as argument.
'''

#import cython
import math
from numpy import cos, sin , arccos, empty, array, sign, sqrt
import numpy as np
from numpy.linalg import norm
from scipy.optimize import linear_sum_assignment
from scipy.sparse import lil_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching, maximum_bipartite_matching
from filterpy.kalman import KalmanFilter
from filterpy.common import Q_discrete_white_noise
from matplotlib.patches import Polygon, Rectangle

import receiverParams as params

class Track() : 
    '''
    Class defining tracks, whose attributes are an identification sequence, a position, a kalman filter, a confidence that is used
    to set the status, a target which is considered to be the track at the next timestamp, a time in state to update the sequence 
    and get ride of lost tracks.
    '''
    def __init__(self, target, target_flow) :

        self._position                     = target._barycentre
        self._size                         = target._size
        self._filter                       = None #Kalman State

        self._wrong                        = False # whether a recognized track has a wrong sequence for the update
        self._sequence                     = []
        self._last_correct_sequence        = []
        self._name                         = None #a name is given to the recognized emitters
        self._correct_payload              = 0 # to compute the message accuracy rate
        self._correct_for                  = 0
        self._time_in_state                = 0
        self._periods                      = 0
        self._valid                        = None #true if the sequence is recognized as an emitter. In this case the sequence is not read anymore and only the location is updated
        self._erased                       = False #true if the track has not been updated for too long and will thus be deleted from the track's list
        self._confidence                   = params.confidence_start
        self._target                       = target
        self.init_position(target_flow)

    def init_position(self, target_flow) :
        '''
        Initialize the kalman filter's properties for this track, which are different depending
        on the optical flow used.
        '''
        (x,y) = self._position

        #TODO : 1.Check results with state without velocities
        #       2.state for coordinates and state for velocities

        f = KalmanFilter(dim_x = 4, dim_z = 4) #dim of the state and dim of the measurement, 2D positions and velocities
                                                #assumption : optical flow is velocity's measurement
        f.x = array([x, y,  target_flow[0], target_flow[1]])
        f.H = array([[1,0,0,0], [0,1,0,0], [0,0,1,0], [0,0,0,1]]) #measurement function

        #TODO Check how to define Q process noise and its dt
        f.B = 0
        f.P = params.process_init
        f.Q = Q_discrete_white_noise(dim=2, dt=params.period, var=params.process_noise, block_size = 2, order_by_dim = False) #Process uncertainty
        self._filter = f

    def update(self) : 
        '''
        At each event frame processed, all tracks are updated : their kalman state, sequence, status (using the confidence) and whether
        we should delete them or not.
        '''
        
        #checking that is an actual update due to emitter blink, so a mutliple of the period
        polarity_coherency = True

        if self._target: #TODO update optical flow in any case and process same flow array only once

            state = int((1-self._target._polarity) / 2) #whether the emitter was previously lit or not
            
            self._periods = round((self._time_in_state)/params.period)
            self._size = self._target._size
                    
            self._position = self._target._barycentre
            if self._periods > 0 : # and abs(self._time_in_state%params.period) < params.sampling_period : #TODO decide whether we check invalid tracks or not ?  
                #print(self._sequence)
                if len(self._sequence) and state != self._sequence[-1] : #we always write the opposite value of the state in the sequence
                    polarity_coherency = False
                
                # for some reason the false polarity stands for an increase in light intensity
                self._sequence += [1-state for i in range(self._periods)]
                
                if (len(self._sequence) >= params.sequence_lenght):
                    self._sequence = self._sequence[-params.sequence_lenght:]
                    self.sequence_reading()

                if self._correct_for >= 11 :
                    self._correct_payload += 1
                    self._correct_for = self._correct_for - 11
                self._time_in_state = 0
        
        if self._valid != False and self._confidence <= 0 : #if a track's confidence is too low,
            #the track is invalid, unless it is already invalid
            self._valid = False
            print("Track classified as invalid")

        if self._time_in_state >= params.time_out or self._confidence < -params.confidence_max: #if the track has not been updated for too long, it is erased
            self._erased = True
            #print("Track lost")

    def sequence_reading(self) : 
        '''
        Update track's confidence by checking its sequence, and classify tracks with it (valid, wrong, recognized)
        '''

        #TODO when valid, still examine the sequence to do checksum.

        # check that the start sequence is contained only once in the sequence, and set the beginning index of the examined sequence just after the identification code
        # print(self._time_in_state, " | ", 1 - int((1-self._target._polarity) / 2), " | ", self._sequence)
        circular_sequence = self._sequence*2
        start_code_pose = findStartCode(circular_sequence)
        payload = None
        

        if start_code_pose :
            examined_sequence = circular_sequence[start_code_pose:start_code_pose+7] #taking only the useful payload
            if not(examined_sequence.count(1) % 2 or findStartCode(examined_sequence)) :
                payload = int("".join(str(x) for x in examined_sequence[:-1]), 2)
        
        #print("reading sequence : ", self._sequence, "|", self._confidence)

        if payload in params.identification.keys() :
            if self._name and payload!=int(self._name) :
                self.isWrong(start_code_pose)
            else :
                self.isCorrect(payload)
        else :
            self.isWrong()

        self._last_correct_sequence = self._sequence.copy()

    def isWrong(self, start_code_pose = None) :
        self._correct_for = 0
        self._confidence -= 1
        if self._name :

            #We reconstruct a correct sequence so that the wrong bit is counted only once
            #we cannot simply use the last correct sequence because we won't be able to recover
            #in case of a shifted sequence, unless there is exactly 1 starting code found

            if False : #start_code_pose :
                format(14, '#011b')
                payload = list(map(int,str(format(self._name, '#08b'))[2:]))
                corrected_sequence = payload + [1 if (payload.count(1)%2) else 0] + params.start_code
                self._sequence = corrected_sequence[-start_code_pose:] + corrected_sequence[:-start_code_pose]
            
            if self._valid : 
                #We only recover sequence for valid sequences, to avoid false positive
                #if the last update is correct by chance
                self._sequence = self._last_correct_sequence[self._periods:] + self._last_correct_sequence[:self._periods]
                self._wrong = True

    def isCorrect(self, payload = None) :
        self._correct_for +=self._periods
        if self._name is None :
            self._name = payload
            #print("payload recognized : ", self._name)
        if self._confidence >= params.confidence_max :
            self._valid = True
        else :
            self._confidence += 2 #TODO find suitable values for confidence modification

    def predict_position(self) : #estimation of the new track's location, taking into account the time and the velocity of the track, can be using optical flow

        #self._filter.Q = Q_discrete_white_noise(dim=2, dt=self._time_in_state, var=params.process_noise, block_size = 2, order_by_dim = False) #Process uncertainty
        dt = self._time_in_state
        self._filter.F = array([[1,0,dt,0], [0,1,0,dt], \
                    [0,0,1,0], [0,0,0,1]]) #State transition matrix

        return self._filter.get_prediction()[0][:2]

    #TODO finish the function
    def kalman_update(self, track_flow = (0,0)):
        '''
        updating the kalman filter state associated to the track (coordinates and velocities)
        in a different way whether we are using optical flow or not, whether we detected an optical
        flow value and whether a target has been assigned to the track
        '''
        measure = False
        R = array([[100,0,0,0], [0,100,0,0], \
                        [0,0,100,0], [0,0,0,100]])
        (newx, newy) = self._filter.x[:2]

        if self._target : #if a target is associated, the position is measured
            newx, newy = self._target._barycentre
            R[0,0], R[1,1] = params.pos_noise, params.pos_noise
            measure = True

        if norm(track_flow) != 0 :
            # print("optical flow has been found: ", track_flow)
            measure = True
            R[2,2], R[3,3] = params.vel_noise, params.vel_noise
        if measure : #if the state had been measured at least in one way (target association or with optical flow)
            self._filter.R = R
            
        self._filter.update(array([newx, newy, track_flow[0], track_flow[1]]))

#A script to update the tracks, that may use optical flow, used at every step using the new target detected
#We are here assuming that targets are correct and are emitters or similar noise sources
#A Kalman filter could be relevant

def targets_tracking_assigning(targets, tracks, valid, optical_flow = []) :
    '''
    This method incorporates new targets to the data and update tracks. This means that it predicts new track's state, associates
    them to the target and decodes their sequences. For unassociated targets, it creates new tracks, and it get rid of the lost tracks.
    '''
    if len(optical_flow):
        mag = norm(optical_flow, axis=2)
    updated_tracks = []

    if len(tracks) and len(targets) :
        assignment(tracks, targets, valid) 

    for track in tracks :
        '''
        after the association, we update the tracks with their new target properties
        '''
        #the update is also processing tracks that have not been associated to a new target
        track._time_in_state += params.sampling_period
        '''
        (newx,newy) = track._target._barycentre
        (predx,predy) = track.predict_position()
        (x,y) = track._position
        print("Prediction closer than current location :", abs(norm((predx-newx, predy -newy))) < abs(norm((x-newx, y - newy))))
        '''
        track._wrong = False
        if len(optical_flow) :
            # print(optical_flow.shape)
            track_flow = fetch_flow(track._filter.x[:2], mag, optical_flow) 
        else :
            track_flow = (0,0)

        track.kalman_update(track_flow) 
        track.update()
        
        if track._target :
            targets.remove(track._target)

        if not(track._erased) :
            track._filter.predict()
            track._target = None
            updated_tracks.append(track) 

    for target in targets : 
        '''
        creating a new track for remaining targets, which have not been identified as existing tracks
        '''
        if len(optical_flow) :
            target_flow = fetch_flow(target._barycentre, mag, optical_flow)
        else :
            target_flow = (0,0)
        new_track = Track(target, target_flow)
        updated_tracks.append(new_track)
        new_track._target = None

    return updated_tracks

def assignment(tracks_to_associate,targets, valid) :
    '''
    This function assigns the tracks given in parameters to targets, thanks to a matching algorithm which uses
    distance as a matching criteria, the aim being to minimize the sum of distances. Before assigning a target 
    to a track, we check whether the target is in the track's tracking window or not.
    '''
    distances = []
    #print(distances.shape)
    for i,track in enumerate(tracks_to_associate) :
        '''
        for each track to associate, we write its distance to each target in the matrix used for the
        matching step
        '''
        row = []
        for j, target in enumerate(targets) :
            shift = (target._barycentre[0] - track._filter.x[0], target._barycentre[1] - track._filter.x[1])
            row.append(abs(norm(shift)))
        distances.append(row)
    
    #distances is a sparse matrix
    #a row is for one track, a column for one target
    #the indices in the list returned give the other group indices for matching
    row, col = linear_sum_assignment(distances) #we are giving a dense matrix and we are then filtering the results
    for (i,j) in zip(row, col) :
        '''
        the row and columns gives the new couples track-target, for each couple we are checking
        if the target is in the tracking window of the track. If so, we confirm the association to this target
        '''
        track  = tracks_to_associate[i]
        target = targets[j]
        trackingwindow = globals()[params.trackingwindow]
        if len(trackingwindow(track, [target])) : #new tracking window functions : returning a list with coordinates and distance of targets in window
            track._target = target
            manage_valid(track, valid)            

def isInWindow(track, targets) : 
    '''
    This function checks whether targets are belonging to the tracking window, a rectangle draw around the
    predicted position of the track. If so, the distance between this position and the target's location is 
    added to the association matrix of the matching algorithm.
    '''
    #A function checking if the target associated is in the track's tracking window, which defines how fast the window is growing
    growing_factor = max(1, track._time_in_state/0.8) #TODO depending on the frequency
    distances = []

    for j,target in enumerate(targets) :
        x_tar, y_tar = target._barycentre[0], target._barycentre[1]
        shift = (x_tar - track._filter.x[0], y_tar - track._filter.x[1])

        if growing_factor > 1 :
            print("BIG WINDOW")
        
        if (abs(shift[0]) <= params.horizontal_shift * growing_factor and abs(shift[1]) <= params.vertical_shift * growing_factor) :
            distances.append((j, norm(shift) + 1))
    
    return distances

def isInTriangleWindow(track, targets) : 
    '''
    This function is similar to isInWindow, but the tracking window is a triangle. The triangle orientation and size
    depends on the predicted track's velocity and hyper parameters defined in ReceiverParams.py. This tracking area is expected to
    be tracking more precisely.
    '''
    #Setting an oriented window, supposingly simulating optical flow based on drone's motion
    #A function checking if the target associated is in the track's tracking window
    #which defines how fast the window is growing

    #First basic model : the optical gives a pixel motion, we are then looking to an triangle towards this direction
    #with the predicted displacement as the triangle's center

    #TODO Handle cases where the optical flow is null
    (x, y, dx, dy) = track._filter.x
    length = norm((dx, dy))
    optical_flow_angle = 0
    if length != 0 :                
        optical_flow_angle = arccos(dx/length) * sign(dy)  #the sign of dy is added because arccos only returns angle in [0;pi] ! 
    adjusted_length = max(params.horizontal_shift, params.beta*length)

    vertice_1 = (track._position[0] + adjusted_length*cos(optical_flow_angle+params.phi), track._position[1] + adjusted_length*sin(optical_flow_angle+params.phi))
    vertice_2 = (track._position[0] + adjusted_length*cos(optical_flow_angle-params.phi), track._position[1] + adjusted_length*sin(optical_flow_angle-params.phi))
    vertice_0 = (track._position[0] - adjusted_length*cos(optical_flow_angle), track._position[1] - adjusted_length*sin(optical_flow_angle))

    poly = Polygon([vertice_1, vertice_2, vertice_0])

    coordinates = [target._barycentre for target in targets]
    inTriangle = poly.get_path().contains_points(coordinates)
    distances = []
    for j, target in enumerate(targets) :
        if inTriangle[j] :
            distances.append((j,norm((target._barycentre[0] - x, target._barycentre[1] - y)) +1))
    return distances

def isInOrientedWindow(track, targets) : 
    '''
    This function is similar to isInWindow, but the tracking window is oriented depending on the predicted velocity's direction
    of the target.
    '''
    (x, y, dx, dy) = track._filter.x
    length = norm((dx, dy))
    growing_factor = max(1/ track._time_in_state/0.8) #TODO adjust depending on frequency
    optical_flow_angle = 0
    if length != 0 :
        optical_flow_angle = arccos(dx/length) * sign(dy)  #the sign of dy is added because arccos only returns angle in [0;pi] ! 
    adjusted_length = growing_factor * max(params.horizontal_shift, params.beta*length)

    start_vertice = (x - params.horizontal_shift*cos(optical_flow_angle)+params.vertical_shift*sin(optical_flow_angle), \
                                y - params.horizontal_shift*sin(optical_flow_angle)-params.vertical_shift*cos(optical_flow_angle)) 

    window = Rectangle(start_vertice, 2*adjusted_length, 2*params.vertical_shift, angle = 180*optical_flow_angle/math.pi)

    coordinates = [target._barycentre for target in targets]
    inRectangle = window.contains_points(coordinates)
    distances = []
    for j, target in enumerate(targets) :
        if inRectangle[j] :
            distances.append((j,norm((target._barycentre[0] - x, target._barycentre[1] - y)) +1))
    return distances

def findStartCode(circular_sequence) :
    '''
    Efficient way to circularly look for the start code in the sequence and find its position.
    '''
    check_string = ''.join(map(str,circular_sequence)) 
    try :
        start_code_pose = check_string.index(''.join(map(str,params.start_code)))
        return start_code_pose + 4
    except ValueError :
        return None

#TODO Extend to the recognized emitters
def manage_valid(track, valid) :
    '''
    This function checks the valid emitters to see if there is no identification error. This 
    happen when a emitter is valid at several location. In this case, this is often due to a new track
    "taking over" the emitter signal. So if those 2 identifications are close to each other, we are
    simply setting the older track to invalid to focus and the new track which should be updated 
    by the emitter.
    '''
    if track._valid :
            emitter = track._name
            for vtrack in valid :
                if vtrack[0]._name == emitter and track != vtrack[0]:
                    if not(vtrack[0]._erased): # the emitter is identified twice in the simulation at the same time
                        if True : #len(isInWindow(vtrack[0], [track._target])) : #if the 2 tracks are close enough, it means that the emitter has just been associated to a new track, then we can remove the old one
                            print("MIGRATING TO A NEW TRACK")
                            if vtrack[1] < track._time_in_state : #TODO Modify with time in state, we are only keeping the newest one
                                track._valid = False
                                track._erased = True
                            else :
                                vtrack[0]._valid = False
                                vtrack[0]._erased = True
                        else :
                            print("ERROR : EMITTER IDENTIFIED TWICE")

def fetch_flow(location, mag, flow, search_size = 5) :
    '''
    For a given location, check the surrounding to find the closest and biggest optical flow value.
    '''
    x,y = location[0]/10, location[1]/10
    start_x, start_y = max(0,int(x - search_size)), max(0,int(y - search_size))
    patch = mag[max(0,int(x - search_size)):min(64,int(x + search_size)), max(0,int(y - search_size)):min(48,int(y + search_size))]
    x_ind, y_ind = np.unravel_index(np.argmax(patch), shape=patch.shape)
    print("argmax : ", np.argmax(patch))
    print("unraveled indices : ", (x_ind, y_ind))
    return flow[start_x + x_ind, start_y+y_ind, :] 


 