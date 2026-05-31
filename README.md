## Famous

This project exploits the fine spatio-temporal resolution of event camera to perform object identification. This task includes tracking over time of objects and decoding of their blinking sequences (Optical Camera Communication). The principle and the implementation of the project is described in [Dynamic Event-based Optical Identification and Communication](https://arxiv.org/abs/2303.07169).
More information can be found here : [FAMOUS²](https://www.fortiss.org/en/research/projects/detail/famous2).

A proof of concept was previously conducted in simulation, using the Neurorobotics Platform. Rosbags were recorded in a simulated environment. Optical Flow using [E-RAFT](https://github.com/uzh-rpg/E-RAFT/blob/main/model/eraft.py) and identification were performed offline.
More information can be found here : [FAMOUS](https://www.fortiss.org/en/research/projects/detail/famous).
The result can be seen in the **simulation** branch.

This work was a collaboration with IBM Research Zürich in the scope of the C4AI. IBM team developed a real time event based optical flow used for tracking: 
[Neuromorphic Optical Flow and Real-time Implementation with Event Cameras](https://arxiv.org/abs/2304.07139).


# Use case

The selected use case for the project is asset monitoring with a drone equipped with a DVS camera and a raspberry pi. Specific objects are equipped with emitters, that are constantly identified, localized and tracked by the on-board camera. The emitters are blinking infrared lights, encoding a binary sequence exploited by the algorithm to identify each asset. The raspberry pi is connected to a computer on the ground, and send udp sockets with the result of the identification at a 10Hz frequency. 

![drone identification](/pictures/drone_fortiss_labs.jpg "Drone built to illustrate the use case")

# Visualization 

A script can visualized the result of the optical flow computation and of the asset identification as shown below : 
![assets visulation](/pictures/cropped_identification_output.png "Visualization of the assets and the optical flow estimation overlayed on the events")
# Requirements

The repo was run with Ubuntu 20.04 and 22.04.
The configuration used to run this script is :

- python 3.7.10
- torch==1.7.0
- torchvision==0.8.0
- PyYAML==5.3.1
- numpy==1.19.2
- pandas==1.3.5
- h5py==2.10.0
- opencv-python==4.4.0.44
- pre-commit
- matplotlib==3.3.2
- progress
- mlflow
- dv==1.0.10
- opencv-python-headless<4.3
- filterpy
- psutil
- numpysocket
- datetime
- scipy
- scikit-learn


# Installation

Python 3 is required to execute the script.

First clone this repository:

> git clone https://git.fortiss.org/neuromorphic-computing/famous.git

It is recommended to create a conda environment, as explained in *setup_Raspberry_Ubuntu_22.04.pdf*, and to install there the needed packages.

# Run the code

For communication between 2 different devices (for instance a compact computer recording and processing events and a remote laptop for visualization), a wifi point can be set with :

> set_wifi_point.sh

To be able to visualize the algorithm output, *receiver/tcp_server.py* has to be launched first, it will create a udp server that can receive optical flow and identification results at a given rate.
Then, run *receiver/main_raspberry_multi_processing.py* to start the computation, either from a recorded file (--input *name of the file.aedat4*), or from a plugged inivation camera.




