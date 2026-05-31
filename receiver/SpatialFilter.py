'''
This file handles targets and regions and is called for each event frame
'''

from numpy import mean, sum, pi, divide,array, transpose, where, absolute, unique, nonzero, arange, repeat, concatenate
from numpy.linalg import norm
from scipy.spatial import KDTree
#from sklearn.cluster import DBSCAN, OPTICS
from dbscan import sklDBSCAN
from time import time

import cv2 as cv
import numpy as np
import receiverParams as params

#A script to filter the events spatially, will depend on the event representation chosen
#Can select clusters by events density/shape

#TODO for the accumulation, choose relevant dbscan parameters, taking into account prefiltering steps.
eps = int((params.min_size/(pi*params.min_shape_ratio))**0.5)
dbscan = sklDBSCAN(eps=eps, min_samples=params.min_size)
kernel = np.ones((eps, eps), np.uint8)
empty_array = np.zeros(())

class Region() :
    '''
    A class for regions : the output of the clustering step in the algorithm, its attributes are the number of events belonging to the
    region, its barycentre which is the mean of the events' location and the polarity which is also based on events polarity (see
    compute_polarity(self))
    '''
    def __init__(self, pixels) :

        self._size          = len(pixels)
        self._pixels        = np.array(pixels) #pixels (tuples (x,y, polarity)) belonging to the region
        self._barycentre    = (0,0)  #region's position on the EBS screen
        self._polarity      = 0      #average polarity of the events belonging to the region, might be a useful information to decode the sequence
        #self._ts            = 0
        self.compute_barycentre()
        self.compute_polarity()
        #self.compute_timestamp()

    def compute_barycentre(self) :
        self._barycentre = np.round(mean(self._pixels[:,:2], axis=0))

    def compute_polarity(self) :

        #the polarity is 1 if the majority of region's pixels have a negative polarity, 
        #-1 if the majority of region's pixels have a positive polarity.
        #0 if the polarity is null on average
        #TODO deal with the different case to know the emitter's state
        self._polarity = round(2*mean(self._pixels[:,2])-1)
        # print("mean polarity : ", sum([2*pixel[2]-1 for pixel in self._pixels])/self._size, "|")

    '''
    def compute_timestamp(self) :
        self._ts = sum([pixel[3]for pixel in self._pixels])/self._size
    '''

def pixel_neighbourhood(event, width=3):
    """
    A method returning all the width^2-1 locations (tuples) directly around a pixel
    """
    x, y = event[0], event[1]
    offset = int(width // 2)
    return tuple((i, j, pol)
                for i in range(max(0,x - offset), min(params.default_width//params.resolution_factor,x + offset + 1))
                    for j in range(max(0,y - offset), min(params.default_height//params.resolution_factor,y + offset + 1))
                        for pol in [0,1]
                            if (i, j) != (x, y))

#TODO Deal with touching emitters|occlusion where the hypothesis above does not apply anymore

def region_labelling_touching_neighbours(eventGroup, localized_events = []) :
    '''
    Iterative clustering method which cluster each unlabelled event with other events that are in 
    its direct surrounding. Then for each new event added to the cluster the step is repeated until no more event are found
    '''
    targets = []
    factor = params.resolution_factor
    start = time()
    localized_events[eventGroup[0], eventGroup[1], eventGroup[2]] = 1
    locating = time() - start

    filtering = 0
    clustering = 0

    for (x,y,polarity) in zip(eventGroup[0], eventGroup[1], eventGroup[2]) :
        if localized_events[x][y][polarity] != 0 :

            cluster_start = time()

            localized_events[x][y][polarity] = 0
            neighbours = [(x,y,polarity)]
            region_size = 0
            new_neighbour_found = 1
            
            while new_neighbour_found : #iterative step

                new_neighbours = neighbours[region_size:]
                new_neighbour_found = 0
                region_size = len(neighbours)

                for nn in new_neighbours : #all the neighbours that have been associated in the last
                    #iteration are checked
                    for (nx,ny,p) in pixel_neighbourhood(nn, width=3) :
                        if localized_events[nx][ny][p] != 0 : #if there is an event at this location
                            #We don't need to check a time window since we already receive events in a small time window
                            #but this condition could be relevant for another event representation
                            neighbours.append((nx,ny,p))
                            localized_events[nx][ny][p] = 0

                new_neighbour_found = region_size < len(neighbours)


            filter_start = time()
            clustering+= filter_start-cluster_start

            if region_size >= params.min_size and region_size <= params.max_size :
                region = Region(neighbours)
                if region._polarity != 0 : #filtering the events triggered by motions
                #for each pixel of the region we are computing its distance to the barycentre, 
                #and  we are taking the biggest one to draw a circular shape.
                    radius = 0
                    for pixel in region._pixels : 
                        distance = norm((region._barycentre[0]-pixel[0],region._barycentre[1]-pixel[1]))
                        if  distance > radius :
                            radius = distance
                    shape_area = pi*radius**2
                    if radius == 0 : # Meaning there is only one event/ several events with the same location
                        targets.append(region)
                    elif region_size / shape_area > params.min_shape_ratio :
                        targets.append(region)
                    else :
                        print("wrong ratio : ", region_size / shape_area)
            
            filtering+= time() - filter_start

    times = [clustering, locating, filtering] 
    return targets, times

def region_labelling_dbscan(eventGroup, localized_events = []) :
    '''
    Density-Based Spatial Clustering of Applications with Noise from scikit-learn
    '''
    start = time()
    targets = []
    events = unique(transpose(eventGroup), axis=0)

    if params.sparse_tracking and np.max(localized_events)!=0:
        number = sum(localized_events, axis=-1)
        pol = absolute(localized_events[:,:,0] - localized_events[:,:,1])
        pixels_activity = divide(number,(1+pol))
        pixels_activity[where(pixels_activity<=3)]=0
        dilated_pixels = dilation(pixels_activity)
        pixels_indices = nonzero(dilated_pixels > 3)
        active_pixels = transpose(pixels_indices) #mean(pixels_activity))) #TODO find suitable condition
        # print("Activity filtering :", len(active_pixels)/len(transpose(nonzero(pixels_activity))))
        locating = time() - start
        cluster_start = time()
        clusters = dbscan.fit_predict(active_pixels)
        clustering = time() - cluster_start

        labelling = 0
        region_size = 1
        label_start = time()

        regions = []
        for idx in set(clusters) :
            if idx != -1 : #-1 is the noise label
                region = where(clusters == idx)[0]
                region_size = len(region)
                neighbours = [active_pixels[event] for event in region]
                if region_size < params.max_size : #TODO Refine condition
                    regions.append((mean(neighbours, axis=0), region_size))

        

        event_tree = KDTree(events[:,:2], leafsize=20, compact_nodes=True, balanced_tree=True)
        for region in regions : 
            radius = round((region[1]/(pi*params.min_shape_ratio))**0.5)
            neighbours = event_tree.query_ball_point(region[0], radius, workers=-1)
            if params.min_size < len(neighbours) < params.max_size :
                region = [(events[idx]) for idx in neighbours]
                targets.append(Region(region)) 
        labelling = time() - label_start
    else : 
        pixels_indices = localized_events
        locating = time() - start
        cluster_start = time()
        if len(events[:,:2]) :
            clusters = dbscan.fit_predict(events[:,:2])
        else :
            clusters = []
        
        clustering = time() - cluster_start

        labelling = 0
        region_size = 1
        label_start = time()

        regions = []
        for idx in set(clusters) :
            if idx != -1 : #-1 is the noise label
                region = where(clusters == idx)[0]
                region_size = len(region)
                neighbours = [events[event] for event in region]
                if region_size < params.max_size : #TODO Refine condition
                    targets.append(Region(neighbours)) 

        labelling = time() - label_start


    times = [clustering, locating, labelling] 
    return targets, pixels_indices, times

def region_labelling_optics(eventGroup, localized_events = []) :
    '''
    Ordering Points To Identify the Clustering Structure from scikit-learn
    '''
    start = time()
    targets = []
    localized_events = transpose(array(eventGroup[:2]//params.resolution_factor))
    locating = time() - start

    cluster_start = time()
    events = transpose(eventGroup)
    eps = (params.min_size*4/(pi*params.min_shape_ratio))**0.5
    clusters = OPTICS(eps=eps, min_samples=params.min_size, metric='euclidean').fit(localized_events)
    clustering = time() - cluster_start

    labelling = 0
    region_idx = 0
    region_size = 1
    while region_size > 0 :

        label_start = time()
        region = where(clusters.labels_ == region_idx)[0]
        region_size = len(region)
        neighbours = [events[event] for event in region]

        if region_size : 
            targets.append(Region(neighbours))
        region_idx+=1
        labelling += time() - label_start

    times = [clustering, locating, labelling] 
    return targets, [], times

def region_labelling_cropped(eventGroup, localized_events = []) :
    '''
    Iterative clustering method which cluster each unlabelled event with other events that are in 
    its direct surrounding. Then for each new event added to the cluster the step is repeated until no more event are found
    '''
    
    targets = []
    start = time()
    localized_events[eventGroup[0], eventGroup[1], eventGroup[2]] = 1
    filtering = 0
    clustering = 0
    neighbours = []
    locating = time() - start

    cluster_start = time()

    #kept cropped region by hand : 393...260... for 1m_static.aedat4 recordings, the other for 500_5m.raw
    xc,yc = 300,229
    for x in [xc-1,xc,xc+1] : #[395,396,397] : #[666,667,668] :
        for y in [yc-1,yc,yc+1] : #[222,223,224] : #[264,265,266] : 
            for polarity in [0,1] :
                if localized_events[x][y][polarity] != 0 :
                    neighbours.append((x,y,polarity))
                    localized_events[x][y][polarity] = 0
    clustering = time() - cluster_start
    filter_start= time()
    if len(neighbours) >= 3 :
        region = Region(neighbours)
        if region._polarity != 0 :
             targets.append(region)
    filtering = time() - filter_start                

    times = [clustering, locating, filtering] 
    return targets, times

def region_labelling_blob(eventGroup, localized_events = []) :
    '''
    TODO find out about this clustering
    '''
    targets = []
    
    for (x,y,ts,polarity) in zip(eventGroup[0], eventGroup[1], eventGroup[2], eventGroup[3]) :
        #After this localization, we can search in a more efficient ways for neighbours
        localized_events[x][y] = 1

    blob_log(localized_events, max_sigma=30, threshold=0.01)
        
    return targets

def region_filtering(regions) :
    '''
    The filtering method that returns target which are input in the tracking script. Only regions with a polarity
    not null are kept, with a shape that is roughly circular.
    '''
    targets = []
    for region in regions :
        count = region._size
        if  count >= params.min_size and count <= params.max_size :
            if region._polarity != 0 : #filtering the events triggered by motions
                #for each pixel of the region we are computing its distance to the barycentre, 
                #and  we are taking the biggest one to draw a circular shape.
                radius = 0
                for pixel in region._pixels : 
                    distance = norm((region._barycentre[0]-pixel[0],region._barycentre[1]-pixel[1]))
                    if  distance > radius :
                        radius = distance
                print("Target radius : ", radius)
                print("Target size is : ", count)
                targets.append(region)
                
                shape_area = pi*radius**2
                if radius == 0 : # Meaning there is only one event/ several events with the same location
                    targets.append(region)
                elif count / shape_area > params.min_shape_ratio :
                    print("CIRCULAR SHAPE")
                print("RATIO IS ----------------------------------------------->",count / shape_area)
            else :
                print("polarity null")
    return targets

def region_update(localized_events, tracks, event_array) : 
    '''
    a function which udpate tracks' polarity only, without a clustering step
    '''

    t0 = time()
    localized_events[event_array[0]//params.resolution_factor, event_array[1]//params.resolution_factor, event_array[2]] = 1
    targets = []
    (width, height) = localized_events.shape[0]-1, localized_events.shape[1]-1
    for track in tracks :
        tx,ty = int(track._position[0]), int(track._position[1])
        radius = round((track._size/(pi*params.min_shape_ratio))**0.5)
        #print("Decoding radius is : ", radius)
        region = []
        
        x_search, y_search = repeat(arange(max(0,tx-radius), min(width,tx+radius)),2*radius), concatenate(repeat([arange(max(0,ty-radius),min(height, ty+radius))],2*radius, axis=0))
        neighbours = nonzero(localized_events[x_search, y_search])
        
        new_size = len(neighbours[1])
        #print("Size ratio: ", new_size/track._size)
        #print("new size: ", new_size)
        if new_size >= 0.45*track._size : #TODO decide on relevant detection's criteria : half the size for turned off emitters
            for i in range(new_size) :
                idx, pol = neighbours[0][i], neighbours[1][i]
                region.append(((x_search[idx], y_search[idx],pol)))
            targets.append(Region(region))
        
        """    
        
        x_search, y_search = arange(tx-radius, tx+radius), arange(ty-radius,ty+radius)
        candidates = transpose(list(itertools.product(x_search, y_search,[0,1])))
        events_idx = nonzero(localized_events[candidates[0], candidates[1], candidates[2]])[0]
        
        
        if len(events_idx) >= 0.4*track._size :
            #print(region)
            region = [(candidates[0][i], candidates[1][i], candidates[2][i]) for i in events_idx]
            targets.append(Region(region))
        """   
    return targets, [time()-t0,0,0]

def region_update_unlocalized(tracks, event_array) : 
    '''
    a function which udpate tracks' polarity only, without a clustering step
    '''
    t0 = time()
    targets = []
    events= unique(transpose(event_array), axis=0)
    event_tree = KDTree(events[:,:2], leafsize=20, compact_nodes=True, balanced_tree=True)
    for track in tracks : 
        radius = round((track._size/(pi*params.min_shape_ratio))**0.5)
        neighbours = event_tree.query_ball_point(track._position, radius, workers=-1)
        if len(neighbours) >= 0.25*track._size : #TODO decide on relevant detection's criteria : half the size for turned off emitters
            region = [(events[idx]) for idx in neighbours]
            targets.append(Region(region))

    return targets, [0,0,0] #[time()-t0,0,0]

def region_update_unlocalized_decoupled(tracks, event_array) : 
    '''
    a function which udpate tracks' polarity only, without a clustering step
    '''
    t0 = time()
    events= unique(transpose(event_array), axis=0)
    event_tree = KDTree(events[:,:2], leafsize=20, compact_nodes=True, balanced_tree=True)
    t1 = time()
    for track in tracks : 
        radius = round((track._size/(pi*params.min_shape_ratio))**0.5)
        neighbours = event_tree.query_ball_point(track._position, radius, workers=-1)
        track._time_in_state += params.sampling_period
        if len(neighbours) >= 0.25*track._size : #TODO decide on relevant detection's criteria : half the size for turned off emitters
            region = [(events[idx]) for idx in neighbours]
            track._target = Region(region)
            track.update()
            track._target = None

    return tracks, [0,t1-t0,time()-t1]

def dilation(active_pixels) :
    img = active_pixels
    img_dilation = cv.dilate(img, kernel , iterations=1)
    return img_dilation