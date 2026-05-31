import rosbag
import csv
import sys

#A program converting rosbag to .csv file, readable by the Prophesee Meta-vision library

if __name__ == '__main__' : # For now, it will read a rosbag of events, not a real-time implementation.

    bag_name = sys.argv[1]
    bag = rosbag.Bag(bag_name)
    rows = []
    for topic, event_frame, t in bag.read_messages(topics=['/quadrotor/dvs/events']) :

        for event in event_frame.events :
            #Format is x,y,t,p for one event (on one line)
            row = [str(event.x), str(event.y), str(event.ts), str(event.polarity)]
            rows.append(row)
    bag.close()   
    print(rows[0])
    csv_path = bag_name.split(".")[0] + ".csv"
    with open(csv_path, 'w', newline='') as csvfile:
            samplewriter = csv.writer(csvfile)
            for row in rows :
                samplewriter.writerow(row) 