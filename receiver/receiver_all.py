''' 
Main script to run the identification process 
It takes a rosbag name and a way to display the results (optional) as arguments
inside the file you can choose if a live display is shown or if a video is saved
It calls other modules for identification and visualization
'''

import time 
from numpy import cos, sin , arccos, array, load, sign, linalg, array, pi
import sys
import subprocess
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.animation as manim
from matplotlib.patches import Arrow, Rectangle, Polygon
from matplotlib.collections import PathCollection
import os
import glob

import rosbag
from cv_bridge import CvBridge

#Receiver scripts
import vis
import receiverParams as p
import SpatialFilter as spatial
import TargetTracking as tracking

def process_event_frame(e) :
    '''
    identification script using the events captured by the dvs plugin. It modifies the tracks kept in memory and displayed, the number
    of recognized tracks which have a wrong sequence at this call, and increment the simulation time using the event array timestamp.
    '''
    global tracks
    global wrong_tracks
    global t

    if e > 0 :
        time_shift = ts[e]-ts[e-1]
        time_shift = time_shift.secs + time_shift.nsecs*(10**-9) 
    else :
        time_shift = 0

    #Computing the simulation time by adding event frame timestamps differences
    t   += time_shift 

    #Getting the corresponding flow map
    flow = get_flow(t,flow_array)

    ### FILTERING STEP ###

    regions = [spatial.Region(pixels) for pixels in labelling(events_array[e])]
    targets = spatial.region_filtering(regions)

    ### TRACKING AND SEQUENCING STEP ###

    tracks = matching(targets, tracks, time_shift, valid, optical_flow = flow)

    for track in tracks :
        '''
        Registering the valid tracks to measure performances
        '''
        valid_tracks = [val[0] for val in valid]
        if track._valid and track._time_in_state == 0 : 
            
            if not(track in valid_tracks) :
                    valid.append([track, t, t]) #traking which tracks were valid, the last and the first update time
            else :
                i = valid_tracks.index(track) 
                valid[i][1] = t

        if track._name != None :
            if track._wrong :
                    wrong_tracks += 1 

    print(f'{100*(t)/total_simtime:06.2f} %', end='\r', flush=True)


if __name__ == '__main__' : # For now, it will read a rosbag of events, not a real-time implementation.

    valid = []

    event_index = -1 #mapping eventarrays to frames with corresponding timestamps
    tracks = []
    wrong_tracks = 0 #count the number of wrong identification, meaning that a recognized track has a wrong sequence at a given update
    displaying = False #True if we are displaying live visualization, False if we are saving a video
    events_array = [] #TODO find a good event representation

    flow_used = "DELAY" #setting the optical flow used : can be "ERAFT" or "DELAY", else, no optical flow is used
    flow_idx  = -1 

    frames = []
    simframes =[]
    poses = []
    ts = []
    t = 0
    count = 0 #give the total number of event

    #getting identification parameters
    labelling = getattr(spatial,p.labelling)
    matching = getattr(tracking,p.matching)

    Region = spatial.Region
    filtering = spatial.region_filtering

    #Integration of optical flow
    name = sys.argv[1].split('.')[0].split('/')[-1]
    
    #TODO Check that only one directory per rosbag is created
    flow_array = []
    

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
        else :
            print(" no delay flow found")

    #we would need to map a flow map to a timestamp. To do so, we can read the number of events from the h5 file
    #TODO Check if it's not already done
    bag = rosbag.Bag(sys.argv[1])
    for topic, content, t in bag.read_messages(topics=['/quadrotor/dvs/events', '/quadrotor/pose',\
                                                                 '/quadrotor/classic/camera','/outside_view/out_camera/image_raw']) :    
        '''
        We are reading the topic from the rosbags, adding their content to arrays. we are indexing the event arrays to map them to
        movie frame to plot a visualization afterward in the correct order. We are also counting the number of events to output the
        total event rate and the event array timestamp for our tracking algorithm.
        '''
        if topic == '/quadrotor/dvs/events' : 
            events_array.append(content.events)
            ts.append(t)
            event_index += 1
            count += len(content.events)

        elif topic == '/quadrotor/pose' :
            poses.append((content,t))
        elif topic == '/quadrotor/classic/camera' :
            frame = CvBridge().imgmsg_to_cv2(content,'rgb8')
            frames.append((frame, event_index))
        else :
            frame = CvBridge().imgmsg_to_cv2(content,'rgb8')
            simframes.append(frame)

    bag.close()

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

    def update(i) :
        '''
        the update function for each visualization step, i.e each new movie frame (30Hz). In each call, the axes are reset and the identificatio algorithm is run
        on all the event arrays that occured between the previous frame and the new one.
        '''
        if display == "split" :
            reset_axes([track_ax,val_ax, opt_ax, out_ax])
            print_ax = out_ax
            flow_ax = opt_ax
            text_align = 10
        else :
            reset_axes([track_ax])
            text_align = 10
            print_ax   = track_ax
            flow_ax    = track_ax

        global tracks
        global wrong_tracks
        global t

        for e in range(frames[i][1], frames[i+1][1]) :
            '''
            identification loop for event array with index e
            '''
            process_event_frame(e)

        pose_index = min(len(poses),round(t/0.02)) # requires to have the same rate for odometry and camera topic
        flow = get_flow(t, flow_array)
        x_new, y_new, c_new = [], [], []
        x_rec, y_rec = [], []
        x_valid, y_valid = [], []
        x_wrong, y_wrong = [], []

        for track in tracks :
            '''
            Visualization loop for each track, with sequence and name displayed for each recognized track,
            and the tracking window as well for valid tracks, with arrows showing the predicted position 
            vs the actual new position 
            '''
            text_pos = 30
            x, y = track._position[0], track._position[1]

            if track._valid == False :
                x_wrong.append(x)
                y_wrong.append(y)

            else :
                emitter = track._name

                if emitter != None :

                    asset = emitter.split("_")[0] + " " + emitter.split("_")[1]

                    if track._wrong :
                        wrong_tracks = wrong_tracks + 1

                    #Visualization of the tracking window
                    text_pos = 10 + int(asset.split(" ")[1])*30
                    if "worker" in asset :
                        text_pos += 180
                    if track._valid :
                        x_valid.append(x)
                        y_valid.append(y)
                        (xpred, ypred) = track.predict_position()
                        (dx, dy) = (xpred - x, ypred - y)
                        predarrow = Arrow(x, y, 4*dx, 4*dy, color = 'blue', width = 5)
                        if display == "all" : 
                            track_ax.add_patch(predarrow)

                        '''
                        angle, magnitude = fetch_flow(xpred, ypred, get_flow(t, flow_array))
                        if (angle, magnitude) != (0,0) :
                            flowarrow = Arrow(x, y, 10  *magnitude*cos(angle), 10 *magnitude*sin(angle), color = 'blue', width = 5)
                            track_ax.add_patch(flowarrow) 
                        '''                    

                        if track._target != None :
                            tarx, tary = track._target._barycentre[0], track._target._barycentre[1]
                            (shiftx, shifty) = (tarx - x, tary - y)
                            #shiftarrow = Arrow(x, y, 5*shiftx, 5*shifty, color = 'green', width = 5)
                            #track_ax.add_patch(shiftarrow)             

                        if p.trackingwindow == "isInWindow" :
                                    
                            growing_factor = max(1,track._time_in_state/0.25)
                            window = Rectangle((xpred-p.horizontal_shift*growing_factor, ypred-p.vertical_shift*growing_factor),\
                                                2*p.horizontal_shift*growing_factor, 2*p.vertical_shift*growing_factor, linewidth=1, edgecolor='r', facecolor='none')

                        else :
                                                
                            length = linalg.norm((dx, dy))
                            direction_angle = 0
                            if length != 0 :
                                direction_angle = arccos(dx/length) * sign(dy)  #the sign of dy is added because arccos only returns angle in [0;pi] ! 
                            adjusted_length = max(p.horizontal_shift, p.beta*length) #adding an absolute tolerance in case of small projection

                            if p.trackingwindow == "isInTriangleWindow" : #Visualization of tracking windows
                                vertice_1 = (xpred + adjusted_length*cos(direction_angle) - p.vertical_shift*sin(direction_angle), \
                                        ypred + adjusted_length*sin(direction_angle) + p.vertical_shift*cos(direction_angle))

                                vertice_2 = (xpred + adjusted_length*cos(direction_angle) + p.vertical_shift*sin(direction_angle), \
                                                ypred + adjusted_length*sin(direction_angle) - p.vertical_shift*cos(direction_angle))
                                vertice_0 = (xpred - adjusted_length*cos(direction_angle), ypred - adjusted_length*sin(direction_angle))
                                window = Polygon([vertice_0, vertice_1, vertice_2], linewidth=1, edgecolor='r', facecolor='none')
                            else :
                                start_vertice = (xpred - p.horizontal_shift*cos(direction_angle)+p.vertical_shift*sin(direction_angle), \
                                ypred - p.horizontal_shift*sin(direction_angle)-p.vertical_shift*cos(direction_angle)) 

                                window = Rectangle(start_vertice, 2*adjusted_length, 2*p.vertical_shift, angle = 180*direction_angle/pi, linewidth=1, edgecolor='r', facecolor='none')

                        # Add the patch to the Axes
                        if display == "all" :
                            track_ax.add_patch(window)
                        if display == "simple" :
                            track_ax.text(x, y - 10, str(asset),  color = "black")
                        elif display == "valid":
                                track_ax.text(x, y - 10, str(asset),  color = "White")
                        if display == "split" :
                            val_ax.text(x, y - 10, str(asset),  color = "White")
                            print_ax.text(text_align, text_pos, str(asset) + ":" + str(track._sequence), color = "White")
                            print_ax.text(text_align, text_pos + 15, "Confidence:" + str(track._confidence) + "|Valid:" + str(track._valid), color = "White")
                        
                    else :
                        x_rec.append(x)
                        y_rec.append(y)

                else :
                    x_new.append(x)
                    y_new.append(y)
                    c_new.append(track._time_in_state/p.time_out)


        #pose and event topics are asynchronous, so we are mapping the pose to index :

        coordinates = poses[pose_index][0].pose.position
        print_ax.text(text_align, 450, 'Pose: x=' +  str(round(coordinates.x,2)) + "; y=" + str(round(coordinates.y,2)) + "; z=" + str(round(coordinates.z,2)), color = "White")
        print_ax.text(text_align, 430, 'time(s) : ' +  str(t), color = "White")
        print_ax.text(text_align, 410, 'Event array : %.1f' %frames[i+1][1], color = "White")
        print(f'{100*(i + 1)/size:06.2f} %', end='\r', flush=True)

        
        if display == "split" : #plotting pictures with track overlay/with the 4 displays
            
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

        elif display == "flow" : #only the optical flow is overlayed over the frames

            if flow_used == "ERAFT" :
                im_track.set_array(vis.arrows(frames[i][0], flow))
            elif flow_used == "DELAY" :
                im_track.set_array(frames[i][0])
                patches = vis.plt_flow(flow)
                for patch in patches :
                    track_ax.add_patch(patch)
            #valid_plot.set_data(x_valid,y_valid)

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
                return  im_track, track_ax, 
        else :
            return valid_plot,  

    size = len(frames)
    previous_time = time.time()
    total_simtime = ts[-1] - ts[0]
    total_simtime = total_simtime.secs + total_simtime.nsecs * (10**-9)
    average_interval = total_simtime / len(ts)
    t = 0
    average_frame_frequency = total_simtime / size

    if len(sys.argv) == 2 : #Standard receiver script without display if no argument are passed in the command line
        #same script than in the update() function, but without visualization steps

        #Getting the corresponding flow map, based on the current timestamp
        for e in range(len(events_array)) :
            process_event_frame(e)
            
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
                ax.set_ylim(0,480)
                ax.set_xlim(0,640)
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
            track_ax  = fig.add_subplot(xlim=(0,640),ylim=(0,480))
            recognized_plot, = track_ax.plot([],[], 'yo', lw=1, markersize=5, label = "recognized")
            valid_plot, = track_ax.plot([],[], 'gs', lw=1, markersize=5, label = "valid")
            wrong_plot, = track_ax.plot([],[], 'ro', lw=1, markersize=5, label = "wrong")
            pos_plot, = track_ax.plot([],[], 'gs', lw=1, markersize=5)
            pol_plot, = track_ax.plot([],[], 'ro', lw=1, markersize=5)
            if display != "simple" :
                im_track = track_ax.imshow(frames[0][0])

        ani = manim.FuncAnimation(fig, update, interval=1, blit=False, save_count=size-1, cache_frame_data = False)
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
            writervideo = manim.FFMpegWriter(fps=round(1/average_frame_frequency))
            ani.save(path, writer=writervideo)

            
            bashCommand = "mv /home/lecomte/Documents/famous/rosbags/script_test/events.mp4 /home/lecomte/Documents/famous/videos/" + bag_name + "_" + display + ".mp4"
            process = subprocess.Popen(bashCommand.split(), stdout=subprocess.PIPE)
            output, error = process.communicate()


    ### PRINTING RESULTS AND SAVING CONFIGURATION AND RESULTS INTO A CSV 
    sim_time = ts[-1]-ts[0]
    sim_time = sim_time.secs + sim_time.nsecs*(10**-9)
    ctime = time.time()-previous_time
    erate = count/sim_time

    print("Clustering used : " + p.labelling)
    print("Tracking used : " + p.trackingwindow)
    print("Matching used : " + p.matching)
    print("Computation time : ", ctime)
    print("Simulation time : " + str(sim_time))
    print("Number of wrong sequences : ", wrong_tracks)
    print("Event rate : ", str(erate))
    validity_ratios = {"Average" : 0}
    total_score = 0

    for valid_duration in valid :
        '''
        Loop to display which emitters where identified and when.
        After the identification, we are recovering all the tracks that were once valid to gather them by emitters
        them a dict is created with emitters as keys and a list of timestamp tuples (beginning and end of identification)
        as arguments.
        '''
        emitter = valid_duration[0]._name
        validity_ratio = round(100*(valid_duration[1] - valid_duration[2])/sim_time,3)

        start, end = round((valid_duration[2]),3), round((valid_duration[1]),3)

        if not(emitter in validity_ratios.keys()) :
            validity_ratios[emitter] = [validity_ratio,[(start, end)]]
        else :
            validity_ratios[emitter][0] += validity_ratio
            validity_ratios[emitter][1].append((start, end))
        total_score += validity_ratio
    if len(valid) :
        validity_ratios["Average"] = total_score/(len(validity_ratios)-1)

    for valid_emitter in validity_ratios :
        print("\n" + valid_emitter + " : ", end ="")
        if valid_emitter != "Average" :
            for (start,end) in validity_ratios[valid_emitter][1] :
                print("valid from " + str(start) + " to " + str(end) + " | ", end="")
            print(validity_ratios[valid_emitter][0])
        else :
            print(validity_ratios[valid_emitter])

    if len(sys.argv) == 2 : #results are written in a the csv file only when no visualization is done.
        p.save_config(validity_ratios, sys.argv[1], ctime, erate, wrong_tracks) #registering this run in a csv file to 
    #keep track of the results and parameters used at this run
    exit()
