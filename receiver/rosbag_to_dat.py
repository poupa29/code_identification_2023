import rosbag
import sys
import numpy as np

#A program converting rosbag to .csv file, readable by the Prophesee Meta-vision library

if __name__ == '__main__' : # For now, it will read a rosbag of events, not a real-time implementation.

    bag_name = sys.argv[1]
    if bag_name.split(".")[1] == "bag" :
        bag = rosbag.Bag(bag_name)
        rows = []
        for topic, event_frame, t in bag.read_messages(topics=['/quadrotor/dvs/events']) :

            for event in event_frame.events :
                #Format is x,y,t,p for one event (on one line)
                timestamp = event.ts.secs + event.ts.nsecs*(10**-9)
                row = (timestamp, event.x, event.y, event.polarity)
                rows.append(row)
        bag.close()   
        print(rows[0])
        dat_path = bag_name.split(".")[0] + ".dat"
        f = DataWriter(dat_path, height=480, width=640)
        f.write(np.array(rows, dtype=[('t', '<u4'), ('x', '<u2'), ('y', '<u2'), ('p', 'u1')]))

        f.close()