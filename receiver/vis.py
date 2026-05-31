### FLOW VISUALIZATION
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.patches import Arrow
import cv2
import numpy as np

def arrows(image, flow, stride=30, factor=20.0): 
    '''
    Returns the same image with the ERAFT optical flow overlayed on it
    '''
    image = image.copy()

    if len(flow) != 1 :
        for y in range(0, flow.shape[0], stride):
            for x in range(0, flow.shape[1], stride):
                if flow[y,x][1] != 0: #valid
                    angle, length = flow[y,x][0], flow[y,x][2]
                    length = length * factor
                    x2 = (int)(x + length * np.sin(angle * np.pi))
                    y2 = (int)(y - length * np.cos(angle * np.pi))
                    cv2.arrowedLine(image, pt1=(x,y), pt2=(x2,y2), color=(255, 0, 0), thickness=2, tipLength=.1)
    return image

def plt_flow(data, scale=5.0): 
    '''
    To display DELAY optical flow, the function returns red arrows representing flow values, as patches to add on a pyplot ax
    '''
    patches = []
    if len(data) == 2 :
        if True in data[1] :
            for y in range(data[0].shape[0]):
                for x in range(data[0].shape[1]):
                    if data[1][y,x] != 0: #valid
                        angle = data[0][y,x]
                        length = 10
                        dx = (int)(length * np.cos(angle))
                        dy = (int)(length * np.sin(angle))
                        patches.append(Arrow(2*x,2*y,3*dx,3*dy, width=scale, color='red'))
    return patches

def draw_flow(FN_FLOW):
    imgF = imageio.imread(FN_FLOW, format='PNG-FI')
    imgFRBG = colors.rgb_to_hsv(imgF)
    imgFRBG[:,:,2] = imgFRBG[:,:,2]/256.0 # normalize entire image to <0,1>
    imgA = arrows(imgF, imgFRBG, factor=50, stride=30) #E-RAFT
    #imgA = arrows(imgF, imgFRBG, factor=150, stride=50) #ROS
    #plt.figure(figsize=(10,12))
    #plt.imshow(imgA)
    return imgA

def get_flow_HSV_angle_valid_magnitude(FN_FLOW):
    '''
    Decodes an ERAFT optical flow picture into a list of values
    '''
    import imageio
    imageio.plugins.freeimage.download()
    imgF = imageio.imread(FN_FLOW, format='PNG-FI')
    imgFRBG = colors.rgb_to_hsv(imgF)
    imgFRBG[:,:,2] = imgFRBG[:,:,2]/256.0 # normalize entire image to <0,1>
    return imgFRBG
    
#Usage e.g.: ros_to_h5('/tmp/full_scene_y_increase_highquality.bag', '/datasets/y_increase')
def ros_to_h5(ros_file, h5_base_path = './h5/', frames = 10, rectify_map = './rectify_map.h5'):
    '''
    A function to convert rosbags into h5 format suitable for ERAFT optical flow computation
    '''
    FN = ros_file
    name = ros_file.split(".")[0].split("/")[-1]
    BASE = h5_base_path + name     
    print(BASE)
    LOGGING_NAME = 'ros' #os.path.basename(BASE)
    Path(BASE + '/test/'+LOGGING_NAME+'/events_left').mkdir(parents=True, exist_ok=True) # create paths
    FN_EVENTS = BASE + '/test/'+LOGGING_NAME+'/events_left/events.h5'
    shutil.copyfile(rectify_map, BASE + '/test/'+LOGGING_NAME+'/events_left/rectify_map.h5')
    FN_FLOW = BASE + '/test/'+LOGGING_NAME+'/image_timestamps.txt'
    FN_FWD = BASE + '/test/'+LOGGING_NAME+'/test_forward_flow_timestamps.csv'
    
    #number of periods for which the flow should be visualized (WARNING: periods must be non-empty)
    FLOW_NUM = 4+2*frames # I don't know why, but it's unclear how many timestamps must be generated to get N frames 
    # 4+2x seems to work
    
    # BASE == name_to_be_passed_to_E-RAFT
    # Folder structure expected by E-RAFT:
    #  <BASE> /test/ <any_name_used_for_logging> / image_timestamps.txt                -- when to generate optic flow
    #                                            / test_forward_flow_timestamps.csv    -- when to test
    #                                            / events_left / events.h5             -- events
    #                                            / events_left / rectify_map.h5        -- camera callibration map
    # This function:
    # * converts ROS to events.h5
    # * generates 'image_timestamps.txt' to indicate when to generate the optical flow output files
    # * uses standard rectify map and dummy test_forward_flow, as we don't have the proper ground-truth for ROS data
    
    X, Y, TS_SEC, TS_NANO, P, images = read_ROS(FN)    
    ## H5 files expect to have data in microseconds, rather than nanoseconds
    TS_MICRO = np.array(TS_SEC)*1000000 + np.array(TS_NANO)//1000
    # ROSBAG files somehow have time multiplied by 100 ??? I had to divide to match correctly the total time.
    TS_TO_DUMP = (TS_MICRO-TS_MICRO[0])
    TS_TO_DUMP_OFFSET = TS_MICRO[0]
    print('Duration: ', TS_TO_DUMP[-1]/1000000, 'seconds')
    print('Offset:', TS_TO_DUMP_OFFSET)
    
    ## H5 file requires to have a milisecond_to_index map that we generate here:
    max_ms = TS_TO_DUMP[-1]//1000
    TS_IDX = np.zeros(max_ms).astype(int)
    idx = 0
    init_idx = 0
    for i in range(1, max_ms):
        while i > (TS_TO_DUMP[idx]//1000):
            idx += 1
            if TS_TO_DUMP[idx-1]//1000 > TS_TO_DUMP[init_idx]//1000:
                init_idx = idx
        TS_IDX[i] = init_idx

    TS_IDX = np.array(list(TS_IDX) + [len(TS_TO_DUMP)]) #append the last index
    #print(len(TS_IDX)) # the map length is more less the number of miliseconds in the recording:
    
    # The offset doesn't really matter, so use a dummy value:
    TS_OFFSET = 10000
    # Generate the H5 file
    f = h5py.File(FN_EVENTS, 'w')
    f.create_dataset('t_offset', shape=(), data=TS_OFFSET, dtype='<i8')
    f.create_dataset('ms_to_idx', data=TS_IDX, dtype='<u8')
    f.create_dataset('events/t', data=TS_TO_DUMP, dtype='uint32')
    f.create_dataset('events/x', data=X, dtype='<u2')
    f.create_dataset('events/y', data=Y, dtype='<u2')
    f.create_dataset('events/p', data= np.array(P)*1 , dtype='uint8')
    fP = f['events']['p'][()]
    f.close()
    
    # ### image_timestamps.txt ###
    # Generate FLOW_NUM "periods" at which the flow will be visualized:
    space = np.linspace(TS_OFFSET, TS_OFFSET+TS_TO_DUMP[-1], num=FLOW_NUM).astype(dtype=int)
    np.savetxt(FN_FLOW, space.transpose(), fmt='%d')
    
    # ### test_forward_flow_timestamps.csv ###
    # Write some dummy values for now:
    np.savetxt(FN_FWD, [[55397507504, 55397607514, 1080],[55397507604, 55397607614, 1090]], delimiter=',', fmt='%d')
    # from_timestamp_us, to_timestamp_us, file_index
    #55397507504, 55397607514, 1080
    
    # After running this script, one can run E-RAFT with:
    print('== Run E-RAFT: ==')
    print('python3 main.py --path '+BASE+' --type standard --visualize')
    print('Flow will be saved to ./saved/' + BASE + '/visualizations/'+LOGGING_NAME+'/*.png')
    return X, Y, TS_SEC, TS_NANO, P, images, TS_TO_DUMP