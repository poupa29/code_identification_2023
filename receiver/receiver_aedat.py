''' 
Main script to run the identification process 
It takes a rosbag name and a way to display the results (optional) as arguments
inside the file you can choose if a live display is shown or if a video is saved
It calls other modules for identification and visualization
'''

from time import time 
from numpy import cos, sin , arccos, array, load, sign, linalg, array, pi, zeros, max,save
import sys
import subprocess
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.animation as manim
from matplotlib.patches import Arrow, Rectangle, Polygon
from matplotlib.collections import PathCollection
from metavision_core import event_io
import os
import glob

#Receiver scripts
import vis
import receiverParams as params
import SpatialFilter as spatial
import TargetTracking as tracking
from dv import AedatFile
from iterator import ExtendedEventsIterator

#Handling aedat4 data instead of rosbags

tracks = []
t = 0
wrong_tracks = 0

#getting identification parameters
labelling = getattr(spatial,params.labelling)
matching = getattr(tracking,params.matching)

def process_event_frame(event_array, time_shift, t, tracks, wrong_tracks, valid, localized_events = [], total_simtime = None) :
    '''
    identification script using the events captured by the dvs plugin. It modifies the tracks kept in memory and displayed, the number
    of recognized tracks which have a wrong sequence at this call, and increment the simulation time using the event array timestamp.
    '''

    #Computing the simulation time by adding event frame timestamps differences
     

    #Getting the corresponding flow map
    if total_simtime :
        flow = get_flow(t,flow_array)
    else :
        flow = [] #TODO Fetch live optical flow

    bottleneck = []
    ### FILTERING STEP ###    
    if params.sparse_tracking : #sparse_tracking

        if params.tracking_period - (t%params.tracking_period) < 5*params.period : 
            #print("ACCUMULATION")
            #events accumulation is done shortly before a clustering/tracking step
            localized_events[event_array[0], event_array[1], event_array[2]] += 1
        if t%params.tracking_period < params.sampling_period :
            save("/home/lecomte/Documents/famous_local_files/Famous2/tracks.npy",tracks, allow_pickle=True)  
            save("/home/lecomte/Documents/famous_local_files/Famous2/events.npy",event_array)   
            targets,times = labelling(event_array, localized_events)
            #TODO Tracking should be here as well, only decoding should be done somewhere else
            #print("not updating")
        else :
            #print("updating")
            #targets, times = spatial.region_update(localized_events, tracks, event_array)
            targets,times = spatial.region_update_unlocalized(tracks, event_array)
    else : 
        targets,times = labelling(event_array, localized_events)
    #print("#####TARGETS##### : ", len(targets))
    bottleneck.append(times)

    t+=time_shift
    ### TRACKING AND SEQUENCING STEP ###

    stamp = time()
    new_tracks = matching(targets, tracks, time_shift, valid, optical_flow = flow)
    bottleneck.append(time() - stamp)
    #print("###TRACKS###: ", len(tracks))
    for track in new_tracks :
        '''
        Registering the valid tracks to measure performances
        '''
        #print(track._sequence, "|",track._name,"|", track._confidence)
        valid_tracks = [val[0] for val in valid]

        if track._valid and track._time_in_state == 0 : 
            if not(track in valid_tracks) :
                    valid.append([track, t, t,0]) #traking which tracks were valid, the last, the first update time and the number of correct messages (total payload) sent
            else :
                i = valid_tracks.index(track) 
                valid[i][1] = t
                valid[i][3] = track._correct_payload
            if track._wrong and  track._name == 42 : #TODO generalize
                wrong_tracks += 1 
    if total_simtime :
        print(f'{100*(t)/total_simtime:06.2f} %', end='\r', flush=True)
    return new_tracks, t, wrong_tracks, valid, bottleneck

def load_flow(name) :
    if flow_used == "ERAFT":
        '''
        Replay experiment with precomputed optical flow : we are checking in the files if the flow has been computed for this rosbag
        first the E-RAFT flow and then the delay flow, if both exist the delay flow is used.
        '''
        path = '/home/lecomte/Documents/famous/E-RAFT/saved/' + name + '/visualizations/ros'
        if os.path.isdir(path) :
            print("getting E-RAFT flow input")
            flows = glob.glob(path + "/inference_*_flow.png")
            flows.sort(key=lambda x: int(x.split('_')[-2])) #sort numerically by the integer at '*' position
            # An example on how to get the flow values:   [angle, (invalid=0, valid=1), magnitude]
            flow_array = [vis.get_flow_HSV_angle_valid_magnitude(flow) for flow in flows]
            
            with open('/home/lecomte/Documents/famous/h5/' + name + '/test/ros/image_timestamps.txt', 'r') as fp:
                for line_count, line in enumerate(fp):
                    pass
            flow_frames = line_count/2 - 4
            flow_size = len(flow_array)
            if flow_size > flow_frames :
                flow_array = []
                print("incorrect flow")
            else :
                return flow_array
        else :
            print("No E-Raft flow found")      
    elif flow_used == "DELAY":
        #already computed flow in .npz format :
        path = '/home/lecomte/Documents/famous/Delay_flow/' + name + '.npz'

        if os.path.isfile(path) :
            print("getting delay flow input")
            with load(path) as loaded_flow :
                angles = loaded_flow['out_angle']
                valids = loaded_flow['out_valid']
            flow_array = (angles, valids)
            print("Delay flow input loaded")
            return flow_array
        else :
            print(" no delay flow found")
    return []
    
def load_event_array(filepath):

    events_array = []
    ts = []
    frames = []
    format = filepath.split(".")[-1]
    if format == "aedat4" :
        print("Loading .aedat4 events...")
        count = 0
        for ev in ExtendedEventsIterator(input_path=filepath, delta_t=round(params.sampling_period*1e6)) :
            if len(ev['x']) :
                count+=ev.size
                ts.append(ev['t'][-1]*1e-6)
                events_array.append([ev['x']//params.resolution_factor, ev['y']//params.resolution_factor, 1-ev['p']]) #we take the opposite polarity value because we are based on the prophesee implementation here.
        height, width = 480,640
     
    elif format == "raw" :
        print("Loading .raw events...")
        count = 0
        for ev in event_io.EventsIterator(input_path=filepath, delta_t=round(params.sampling_period*1e6)) :
            if len(ev['x']) :
                count+=ev.size
                ts.append(ev['t'][-1]*1e-6)
                events_array.append([ev['x']//params.resolution_factor, ev['y']//params.resolution_factor, 1-ev['p']]) #polarities are inverted for prophesee and inivation camera
        height, width = 720,1280
    return events_array, ts, frames, height, width, count

def summary(wrong_tracks, valid, live, total_time, t, loading_time = 0, tracking_time = 0, clustering_time = 0, erate = 0) :
         ### PRINTING RESULTS AND SAVING CONFIGURATION AND RESULTS INTO A CSV 

        ctime = total_time

        
        print("Clustering used : " + params.labelling)
        print("Tracking used : " + params.trackingwindow)
        print("Matching used : " + params.matching)
        print("clustering time : ", clustering_time)
        print("tracking time : ", tracking_time)
        print("processed time : ", t)
        print("computation time : ", total_time)
        print("Real time ratio : ", t/total_time)
        if not live :
            print("Event rate (offline only) : ", erate)
        validity_ratios = {"Average" : 0}
        total_score = 0
        mar, bar = 0, 0

        for valid_duration in valid :
            '''
            Loop to display which emitters where identified and when.
            After the identification, we are recovering all the tracks that were once valid to gather them by emitters
            them a dict is created with emitters as keys and a list of timestamp tuples (beginning and end of identification)
            as arguments.
            '''
            emitter = valid_duration[0]._name
            validity_ratio = round(100*(valid_duration[1] - valid_duration[2])/t,3)

            start, end = round((valid_duration[2]),3), round((valid_duration[1]),3)

            if not(emitter in validity_ratios.keys()) :
                validity_ratios[emitter] = [validity_ratio, valid_duration[3], [[start, end]]]
            else :
                old_end = validity_ratios[emitter][2][-1][1]
                if old_end < end : 
                    if old_end> start : #overlapping tracks
                        validity_ratios[emitter][2][-1][1] = end
                        start = old_end
                    else :
                        validity_ratios[emitter][2].append([start, end])
                    validity_ratio = 100*(end - start)/t
                    validity_ratios[emitter][0] += validity_ratio
                    validity_ratios[emitter][1] += valid_duration[3]

                
            total_score += validity_ratio

        if len(valid) :
            average = total_score/(len(validity_ratios)-1)
            validity_ratios["Average"] = average
            bar = 100 * (params.frequency*validity_ratios[42][0]*t/100 - wrong_tracks) / (params.frequency*validity_ratios[42][0]*t/100)
            print("Bit accuracy rate : ", bar, "%")

        for valid_emitter in validity_ratios :
            print("\n", valid_emitter," : ", end ="")
            if valid_emitter != "Average" :
                for (start,end) in validity_ratios[valid_emitter][2] :
                    print("valid from " + str(start) + " to " + str(end) + " | ", end="")
                print(validity_ratios[valid_emitter][0])
                print(validity_ratios[valid_emitter][1])#number of correct payload
                new_mar = 10e3*validity_ratios[valid_emitter][1]/round(t*validity_ratios[valid_emitter][0]/(params.period*11))
                if new_mar > mar and valid_emitter==42 :
                    mar = new_mar
                print("Message accuracy rate : ", 10e3*validity_ratios[valid_emitter][1]/round(t*validity_ratios[valid_emitter][0]/(params.period*11)), "%")
            else :
                print(validity_ratios[valid_emitter])
                

        return validity_ratios, ctime, erate, bar, mar

def reset_axes(axes) :
    '''
    Between each visualization loop, we need to clear the axes
    '''
    displays = ["Tracks","Valid Tracks","Optical Flow","Simulation View"]
    for i,ax in enumerate(axes) :
        ax.texts, ax.patches = [], []
        ax.set_title(displays[i])
        
    potential = axes[0].findobj(PathCollection) #should be the ax with all tracks
    if len(potential) :
        potential[0].remove()  

def get_flow(t, flow_array) :
    '''
    Getting the vector field at a time t from the precomputed optical flow
    '''
    #TODO Handle potential offset and actually use the global index
    flow = array([])
    global flow_idx #we are using a global index to process each flow array only once

    if len(flow_array) : 
        if flow_used == "ERAFT" :
            new_flow_idx = int(t / total_simtime * len(flow_array) - 1) 
            if flow_idx < new_flow_idx :
                flow_idx = new_flow_idx
            flow = flow_array[flow_idx]
        elif flow_used == "DELAY" : 
            new_flow_idx = int(t / total_simtime * len(flow_array[0]) - 1) 
            if flow_idx < new_flow_idx :
                flow_idx = new_flow_idx
            flow = (flow_array[0][flow_idx],flow_array[1][flow_idx])
        if len(flow) == 0 : #TODO Fix this case
            #if there is no newer flow value/an invalid flow value, we are still adding a value
            #to differentiate this case from one without flow
            print("invalid flow")
            flow=[""]
    return flow 

def update(i, events_array, ts, total_simtime = None) :

    global tracks, t, wrong_tracks, valid
    '''
    the update function for each visualization step, i.e each new movie frame (20Hz). In each call, the axes are reset and the identification algorithm is run
    on all the event arrays that occured between the previous frame and the new one.
    '''
    if display == "split" :
        reset_axes([track_ax,val_ax, opt_ax, out_ax])
        print_ax = out_ax
        flow_ax = opt_ax
        text_align = 10
    else :
        reset_axes([track_ax])
        text_align = -240
        print_ax   = track_ax
        flow_ax    = track_ax

    if i > len(frames)-1 :
        plt.close()
        return
    for idx in range(frames[i][1], frames[i+1][1]) :
        '''
        identification loop for event array with index e
        '''

        if idx > 0 :
            time_shift = ts[idx]-ts[idx-1]
        else :
            time_shift = 0

        tracks, t, wrong_tracks, valid, bottleneck = process_event_frame(events_array[idx], time_shift, t, tracks, wrong_tracks, valid)

    #print("#####TRACKS FRAME##### : ", len(tracks))
    #pose_index = min(len(poses),round(t/0.02)) # requires to have the same rate for odometry and camera topic
    flow = get_flow(t, flow_array)
    x_new, y_new, c_new = [], [], []
    x_rec, y_rec = [], []
    x_valid, y_valid = [], []
    x_wrong, y_wrong = [], []

    x_pos, y_pos = [], []
    x_neg, y_neg = [], []

    

    for idx,track in enumerate(tracks) :
        '''
        Visualization loop for each track, with sequence and name displayed for each recognized track,
        and the tracking window as well for valid tracks, with arrows showing the predicted position 
        vs the actual new position 
        '''
        text_pos = 30
        x, y = track._position[0], track._position[1]

        if track._target != None :
            for ev in track._target._pixels :
                if ev[2] == 0 :
                    x_pos.append(ev[0])
                    y_pos.append(ev[1])
                else :
                    x_neg.append(ev[0])
                    y_neg.append(ev[1])
                    
        if track._valid == False :
            x_wrong.append(x)
            y_wrong.append(y)
        else :
            emitter = track._name
            text_pos = 10 + idx*30
            print_ax.text(text_align, text_pos, str(emitter) + ":" + str(track._sequence), color = "Black")
            print_ax.text(text_align, text_pos + 15, "Confidence:" + str(track._confidence) + "|Valid:" + str(track._valid), color = "Black")   

            if emitter != None :

                asset = str(emitter) #emitter.split("_")[0] + " " + emitter.split("_")[1]

                if track._wrong :
                    wrong_tracks = wrong_tracks + 1

                #Visualization of the tracking window
                #text_pos = 10 + int(asset.split(" ")[1])*30
                if "worker" in asset :
                    text_pos += 180

                
                if track._valid :
                    x_valid.append(x)
                    y_valid.append(y)
                    (xpred, ypred) = track.predict_position()
                    (dx, dy) = (xpred - x, ypred - y)
                    predarrow = Arrow(x, y, 4*dx, 4*dy, color = 'blue', width = 5)
                    track_ax.add_patch(predarrow)

                    '''
                    angle, magnitude = fetch_flow(xpred, ypred, get_flow(t, flow_array))
                    if (angle, magnitude) != (0,0) :
                        flowarrow = Arrow(x, y, 10  *magnitude*cos(angle), 10 *magnitude*sin(angle), color = 'blue', width = 5)
                        track_ax.add_patch(flowarrow) 
                    '''                    

                        #shiftarrow = Arrow(x, y, 5*shiftx, 5*shifty, color = 'green', width = 5)
                        #track_ax.add_patch(shiftarrow)             

                    if params.trackingwindow == "isInWindow" :
                                
                        growing_factor = max(1,track._time_in_state/0.25)
                        window = Rectangle((xpred-params.horizontal_shift*growing_factor, ypred-params.vertical_shift*growing_factor),\
                                            2*params.horizontal_shift*growing_factor, 2*params.vertical_shift*growing_factor, linewidth=1, edgecolor='r', facecolor='none')

                    else :
                                            
                        length = linalg.norm((dx, dy))
                        direction_angle = 0
                        if length != 0 :
                            direction_angle = arccos(dx/length) * sign(dy)  #the sign of dy is added because arccos only returns angle in [0;pi] ! 
                        adjusted_length = max(params.horizontal_shift, params.beta*length) #adding an absolute tolerance in case of small projection

                        if params.trackingwindow == "isInTriangleWindow" : #Visualization of tracking windows
                            vertice_1 = (xpred + adjusted_length*cos(direction_angle) - params.vertical_shift*sin(direction_angle), \
                                    ypred + adjusted_length*sin(direction_angle) + params.vertical_shift*cos(direction_angle))

                            vertice_2 = (xpred + adjusted_length*cos(direction_angle) + params.vertical_shift*sin(direction_angle), \
                                            ypred + adjusted_length*sin(direction_angle) - params.vertical_shift*cos(direction_angle))
                            vertice_0 = (xpred - adjusted_length*cos(direction_angle), ypred - adjusted_length*sin(direction_angle))
                            window = Polygon([vertice_0, vertice_1, vertice_2], linewidth=1, edgecolor='r', facecolor='none')
                        else :
                            start_vertice = (xpred - params.horizontal_shift*cos(direction_angle)+params.vertical_shift*sin(direction_angle), \
                            ypred - params.horizontal_shift*sin(direction_angle)-params.vertical_shift*cos(direction_angle)) 

                            window = Rectangle(start_vertice, 2*adjusted_length, 2*params.vertical_shift, angle = 180*direction_angle/pi, linewidth=1, edgecolor='r', facecolor='none')

                    # Add the patch to the Axes
                    track_ax.add_patch(window)
                    if display == "simple" :
                        track_ax.text(x, y - 10, str(asset),  color = "black")
                    else :
                        if display == "split" :
                            val_ax.text(x, y - 10, str(asset),  color = "White")
                        else :
                            track_ax.text(x, y - 10, str(asset),  color = "White")
                    
                else :
                    x_rec.append(x)
                    y_rec.append(y)

            else :
                x_new.append(x)
                y_new.append(y)
                c_new.append(track._time_in_state/params.time_out)


    #Pose and event topics are asynchronous, so we are mapping the pose to index :

    #coordinates = poses[pose_index][0].pose.position
    #print_ax.text(text_align, 450, 'Pose: x=' +  str(round(coordinates.x,2)) + "; y=" + str(round(coordinates.y,2)) + "; z=" + str(round(coordinates.z,2)), color = "White")
    print_ax.text(text_align, 430, 'time(s) : ' +  str(t), color = "Black")
    print_ax.text(text_align, 410, 'Event array : %.1f' %frames[i+1][1], color = "Black")
    print(f'{100*(i + 1)/size:06.2f} %', end='\r', flush=True)

    
    if display == "split" : #Plotting pictures with track overlay/with the 4 displays
        
        im_val.set_array(frames[i][0])
        im_track.set_array(frames[i][0])
        if flow_used == "ERAFT" :
            im_flow.set_array(vis.arrows(frames[i][0], flow))
        elif flow_used == "DELAY" :
            im_flow.set_array(frames[i][0])
            patches = vis.plt_flow(flow)
            for patch in patches :
                opt_ax.add_patch(patch)
        if len(simframes) : 
            im_out.set_array(simframes[i])
        track_ax.scatter(x_new,y_new, c=c_new, cmap = 'Blues')  
        recognized_plot.set_data(x_rec,y_rec)
        valid_plot.set_data(x_valid,y_valid)
        valid_only_plot.set_data(x_valid,y_valid)
        wrong_plot.set_data(x_wrong,y_wrong)

    elif display == "flow" : #Only the optical flow is overlayed over the frames

        if flow_used == "ERAFT" :
            im_track.set_array(vis.arrows(frames[i][0], flow))
        elif flow_used == "DELAY" :
            patches = vis.plt_flow(flow)
            for patch in patches :
                opt_ax.add_patch(patch)
        valid_plot.set_data(x_valid,y_valid)

    elif display == "valid" : #only valid tracks are overlayed

        valid_plot.set_data(x_valid,y_valid)
        im_track.set_array(frames[i][0])

    elif display == "all" : #all the tracks and the flow are overlayed over the frames

        valid_plot.set_data(x_valid,y_valid)
        track_ax.scatter(x_new,y_new, c=c_new, cmap = 'Blues')  
        recognized_plot.set_data(x_rec,y_rec)
        wrong_plot.set_data(x_wrong,y_wrong) 
        im_track.set_array(frames[i][0])

    else : #only the different tracks are displayed
        pos_plot.set_data(x_pos,y_pos)
        neg_plot.set_data(x_neg, y_neg)
        valid_plot.set_data(x_valid,y_valid)
        track_ax.scatter(x_new,y_new, c=c_new, cmap = 'Blues')   
        recognized_plot.set_data(x_rec,y_rec)
        wrong_plot.set_data(x_wrong,y_wrong)  
        fig.legend()
        return valid_plot, #return track_ax, if it's a live display
    
    fig.legend()
    if displaying :
        if display == "split" :
            #returning axes after images so images are not hiding the tracks
            return  im_flow, im_out, im_track, im_val, val_ax, opt_ax, out_ax,track_ax,
        else :
            return im_track, track_ax, 
    else :
        return valid_plot,  

def toRosTime(timestamp): #timestamp in us
    return rospy.Time.from_sec( timestamp * 1e-6 )

def reset_condition(curr, last): #aedat timestamps in s
    return True if (curr - last)>= params.sampling_period else False

def compute_event_concentration(event_array) : #see if an event array is too long and we loose temporal coherency/too noisy and we need to collapse events
    
    event_count = [[0 for y in range(height)] for x in range(width)]
    for event in event_array :
        event_count[event[0]][event[1]]+=1
    max = 0
    for row in event_count :
        for pixel in row :
            if pixel > max : 
                max = pixel

    print("Max number of events to collapse : ", max)

if __name__ == '__main__' : # For now, it will read a rosbag of events, not a real-time implementation.

    valid = []

    tracks = []
    wrong_tracks = 0 #count the number of wrong identification, meaning that a recognized track has a wrong sequence at a given update
    displaying = True #True if we are displaying live visualization, False if we are saving a video

    flow_used = "DELAY" #setting the optical flow used : can be "ERAFT" or "DELAY", else, no optical flow is used
    flow_idx  = -1 

    simframes =[]
    poses = []
    t = 0

    #we would need to map a flow map to a timestamp. To do so, we can read the number of events from the h5 file
    #TODO Check if it's not already done

    #Integration of optical flow

    path = sys.argv[1]
    name = path.split('.')[0].split('/')[-1]
    previous_time = time()
    flow_array = load_flow(name)   

    start_load = time()
    events_array, ts, frames, height, width, count = load_event_array(path)
    loading_time = time()-start_load

    print("Aedat recording loaded")
    print("Camera dimension:", (height, width))

    size = len(frames)
    total_simtime = ts[-1] - ts[0]
    average_interval = total_simtime / len(ts)
    t = 0
    clustering_time =  0
    tracking_time = 0
    locating_time = 0
    filtering_time = 0
    registering_time = 0

    if size :
        average_frame_frequency = total_simtime / size

    if len(sys.argv) == 2 : #Standard receiver script without display if no argument are passed in the command line
        #same script than in the update() function, but without visualization steps
        localized_events = zeros((width//params.resolution_factor+1,height//params.resolution_factor+1, 2))
        #Getting the corresponding flow map, based on the current timestamp
        try :

            loop_total = 0
            for idx, event_array in enumerate(events_array) :

                if idx > 0 :
                    time_shift = ts[idx]-ts[idx-1]
                else :
                    time_shift = 0

                loop_time = time()
                tracks, t, wrong_tracks, valid, bottleneck = process_event_frame(event_array, time_shift, t, \
                                                                                     tracks, wrong_tracks, valid, \
                                                                                            localized_events = localized_events, total_simtime = total_simtime) 
                loop_total += time() - loop_time

                locating_time += bottleneck[0][1]
                filtering_time += bottleneck[0][2]
                clustering_time += sum(bottleneck[0])
                tracking_time += bottleneck[1]

            print("locating time : ", locating_time)
            print("filtering time : ", filtering_time)
            print("total computation time/recording time : ", loop_total/t)
        except KeyboardInterrupt :
            print("Interrupted")
    else :
        '''
        If a display argument is used, a figure is initialized, depending on which option we are choosing
        and the update function is called
        '''
        
        display = sys.argv[2]
        arrows = []

        if display == "split" :
            
            fig, ((val_ax,track_ax),(opt_ax,out_ax)) = plt.subplots(2,2, sharex=True, sharey=True, figsize=(12,9))
            fig.tight_layout()
            displays = ["Valid Tracks","Tracks","Optical Flow","Simulation View"]

            for i, ax in enumerate([val_ax, track_ax, opt_ax, out_ax]) :
                ax.set_title(displays[i])
                ax.set_ylim(0,height)
                ax.set_xlim(0,width)
                ax.axis("off")

            valid_only_plot, = val_ax.plot([],[], 'gs', lw=1, markersize=2)
            new_plot, = track_ax.plot([],[], 'bo', lw=1, markersize=2)
            recognized_plot, = track_ax.plot([],[], 'yo', lw=1, markersize=2, label = "recognized")
            valid_plot, = track_ax.plot([],[], 'gs', lw=1, markersize=2, label = "valid")
            wrong_plot, = track_ax.plot([],[], 'ro', lw=1, markersize=2, label = "wrong")
            im_flow = opt_ax.imshow(frames[0][0])
            im_val = val_ax.imshow(frames[0][0])
            im_track = track_ax.imshow(frames[0][0])
            if len(simframes) :
                im_out = out_ax.imshow(simframes[0])
                out_ax.invert_yaxis()
            matplotlib.rcParams.update({'font.size': 10})
            matplotlib.rcParams.update({'lines.markersize': 4})
        else : 
            fig = plt.figure()
            plt.axis("off")
            track_ax  = fig.add_subplot(xlim=(-250,width),ylim=(0,height))
            recognized_plot, = track_ax.plot([],[], 'yo', lw=1, markersize=5, label = "recognized")
            valid_plot, = track_ax.plot([],[], 'gs', lw=1, markersize=5, label = "valid")
            wrong_plot, = track_ax.plot([],[], 'ro', lw=1, markersize=5, label = "wrong")
            pos_plot, = track_ax.plot([],[], 'gs', lw=1, markersize=2)
            neg_plot, = track_ax.plot([],[], 'rs', lw=1, markersize=2)
            pol_plot, = track_ax.plot([],[], 'ro', lw=1, markersize=5)
            if display != "simple" :
                im_track = track_ax.imshow(frames[0][0])
        
        try :
            ani = manim.FuncAnimation(fig, update, interval=1, blit=False, fargs=(events_array, ts, total_simtime), save_count=size-2, repeat= False, cache_frame_data = False)
            #TODO Find a way to plot AND to save the video
            if  displaying : 
                '''
                An animation is displayed in full screen if displaying is set to True.
                '''
                mng = plt.get_current_fig_manager()
                mng.full_screen_toggle()
                plt.show()  
            else : 
                '''
                Else, a video is saved.
                '''
                bag_name = sys.argv[1].split(".")[0]
                path = r"/home/lecomte/Documents/famous/rosbags/script_test/events.mp4"
                writervideo = manim.FFMpegWriter(fps=round(2/average_frame_frequency))
                ani.save(path, writer=writervideo)

                
                bashCommand = "mv /home/lecomte/Documents/famous/rosbags/script_test/events.mp4 /home/lecomte/Documents/famous/videos/" + bag_name + "_" + display + ".mp4"
                process = subprocess.Popen(bashCommand.split(), stdout=subprocess.PIPE)
                output, error = process.communicate()

        except KeyboardInterrupt :
            print("Interrupted")


    validity_ratios, ctime, erate, bar, mar = summary(wrong_tracks, valid, False, loop_total, t, loading_time=loading_time, clustering_time=clustering_time, tracking_time=tracking_time, erate=count/total_simtime)

    if len(sys.argv) == 2 : #results are written in a the csv file only when no visualization is done.
        params.save_config(validity_ratios, sys.argv[1], erate, bar, mar, ctime) #registering this run in a csv file to 
    #keep track of the results and parameters used at this run
    exit()
