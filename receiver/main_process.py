# TODO: remove unwanted imports
import signal
import dv_processing as dv
from identification_process import IdentificationProcess
from optical_flow_process import OpticalFlowProcess
from visualisation_process import VisualisationProcess

import numpy as np
#import cython
from time import process_time
import struct
import receiverParams as params
import psutil as ps
import argparse
import os
from datetime import timedelta, datetime
from torch import multiprocessing as tmp

class MainProcess(tmp.Process):
    """
    Thread reading events from the camera and managing other scripts.
    """
    def __init__(self, path=None):

        super(MainProcess, self).__init__()
        self.parser = argparse.ArgumentParser()

        # UNet_time_lens_spike_RN voxel 6: 3 encoders, 32 channels: AAEE: 0.868
        # self.parser.add_argument("--runid", help="mlflow run", default="cd12c94d466f4fb5a11394edb96a5b06")
        # high quality flow

        # UNet_time_lens_spike_RN voxel 6: 2 encoders, 24 channels: AAEE: ??
        self.parser.add_argument("--runid", help="mlflow run", default="152f810f32e648d8a17f2652c4d8d9d4")
        # shallow network

        # UNet_time_lens_spike_RN voxel 6: only 16 channels: AAEE: 0.932
        # self.parser.add_argument("--runid", help="mlflow run", default="5c004bb4767f47afaee1880e0b672ec7")
        # faster flow

        self.parser.add_argument(
            "--config",
            default="configs/eval_DVS.yml",
            help="config file, overwrites mlflow settings",
        )
        self.parser.add_argument(
            "--device",
            default="cpu",
        )
        self.parser.add_argument(
            "--window_width",
            type=int,
            default=80000,
        )
        self.parser.add_argument(
            "--dense",
            type=int,
            default=0,
        )
        self.parser.add_argument(
            "--num_workers",
            type=int,
            default=1,
        )
        self.parser.add_argument(
            "--vis",
            type=bool,
            default=False,
        )
        self.parser.add_argument(
            "--input",
            type=str,
            default="inivation",
        )
        self.arguments = self.parser.parse_args()

        os.environ["OMP_NUM_THREADS"] = str(self.arguments.num_workers)  # export OMP_NUM_THREADS=1
        os.environ["OPENBLAS_NUM_THREADS"] = str(self.arguments.num_workers)  # export OPENBLAS_NUM_THREADS=1
        os.environ["MKL_NUM_THREADS"] = str(self.arguments.num_workers)  # export MKL_NUM_THREADS=1
        os.environ["VECLIB_MAXIMUM_THREADS"] = str(self.arguments.num_workers)  # export VECLIB_MAXIMUM_THREADS=1
        os.environ["NUMEXPR_NUM_THREADS"] = str(self.arguments.num_workers)
        
        # Initiate the server, needs stream definition to initiate
        #stream = dv.io.Stream.EventStream(0, "events", "TEST_DATA", self.resolution)
        #self.server = dv.io.NetworkWriter("9.241.156.93", 10101, stream)

    def configure_inivation(self) :

        sensitivity = dv.io.CameraCapture.BiasSensitivity(2)
        self.capture.setDVSBiasSensitivity(sensitivity) 
        self.capture.setDVSGlobalHold(True) 
        # Configure event sensitivity.
        #efps = dv.io.CameraCapture.InputBase.DVXeFPS(8)
        #camera.setDVSGlobalHold(True) # Configure global hold setting, default=true.
        #camera.setDVXplorerGlobalReset(False) # Configure global reset setting, default=false.
        #camera.setDVXplorerEFPS(efps) # Configure event-frame readouts per second.

    def send_identification(self, events) :
        self.id_events_queue.put(events.numpy())

    def send_flow(self, events) :
        if len(events) :
            self.of_events_queue.put(events.numpy())

    def run(self) :
        # Setup capture object
        if self.arguments.input == "inivation" :
            self.recording_enabled = True
            self.capture = dv.io.CameraCapture()
            self.resolution = self.capture.getEventResolution()
            config = dv.io.MonoCameraWriter.EventOnlyConfig("DVXplorer_sample", self.resolution)
            # Create the writer instance, it will only have a single event output stream.
            self.writer = dv.io.MonoCameraWriter("recording" + str(datetime.now())+ ".aedat4", config)

            self.configure_inivation()
        
        elif self.arguments.input == "prophesee" :
            print("Prophesee input not implemented yet")
            exit()
        
        else :
            self.recording_enabled = False
            print("Processing recording at:" + self.arguments.input)
            self.capture = dv.io.MonoCameraRecording(self.arguments.input)
            self.resolution = self.capture.getEventResolution()
            config = dv.io.MonoCameraWriter.EventOnlyConfig("DVXplorer_sample", self.resolution)

        self.id_slicer = dv.EventStreamSlicer()
        self.id_filter = dv.EventFilterChain()
        self.id_slicer.doEveryTimeInterval(timedelta(seconds=params.sampling_period), self.send_identification)
        self.id_filter.addFilter(dv.noise.BackgroundActivityNoiseFilter(self.resolution, backgroundActivityDuration=timedelta(milliseconds=2)))
        self.id_filter.addFilter(dv.RefractoryPeriodFilter(self.resolution, timedelta(seconds=params.period/2)))

        self.of_slicer = dv.EventStreamSlicer()
        self.of_filter = dv.EventFilterChain()
        self.of_slicer.doEveryTimeInterval(timedelta(seconds=0.2),self.send_flow) # Time Accumulation
        #of_slicer.doEveryNumberOfEvents(self.flow_thread.arguments.window_width,self.optical_flow) # Size Accumulation
        self.of_filter.addFilter(dv.noise.BackgroundActivityNoiseFilter(self.resolution, backgroundActivityDuration=timedelta(milliseconds=2)))
        self.of_filter.addFilter(dv.RefractoryPeriodFilter(self.resolution, timedelta(milliseconds=2)))

        # main process shared queues
        self.id_events_queue = tmp.Queue()
        self.of_events_queue = tmp.Queue()
        self.flow_queue = tmp.Queue()
        self.tracks_queue = tmp.Queue()
        self.vis_events_queue = tmp.Queue()
        self.vis_packets_queue = tmp.Queue()

        self.start_time = process_time()
        print("Start decoding")

        try :

            flow_enabled = False
            id_enabled = True
            self.processes = []
            if flow_enabled :
                self.processes.append(OpticalFlowProcess(self))

            if id_enabled :
                self.processes.append(IdentificationProcess(self))
            
            self.processes.append(VisualisationProcess(self))

            for process in self.processes :
                process.start()
            duration = timedelta(0)
            while self.capture.isRunning() : #self.id_process.is_alive() and self.of_process.is_alive() and  self.capture.isRunning() :
                events = self.capture.getNextEventBatch()

                if events is not None :
                    duration+=events.duration()
                    # Put events into the events queues
                    if id_enabled : # enabling identification
                        self.id_filter.accept(events)
                        id_events = self.id_filter.generateEvents()
                        self.id_slicer.accept(id_events)
                    if flow_enabled : # enabling optical flow
                        self.of_filter.accept(events)
                        of_events = self.of_filter.generateEvents()
                        self.of_slicer.accept(of_events)
                    
                    if self.recording_enabled :
                        self.writer.writeEvents(events) #keeping raw events for the recordings

                #print(f"Available memory: {ps.virtual_memory().available * 100 / ps.virtual_memory().total} %")
                if ps.virtual_memory().available / ps.virtual_memory().total < 0.05 :
                    print("Not enough memory available. Exiting...")
                    self.finish()

        except (struct.error, KeyboardInterrupt) as e :

            if e == KeyboardInterrupt :
                # self.kill()

                print("KeyBoard Interrupted")

            if e == struct.error :
                # self.kill()

                print("End of stream")
            
            self.finish()

        except Exception as e :
            print(e)
            self.finish()
        """ finally:
            print("Finally : ", duration)
            for process in self.processes :
                process.join() """
        #except struct.error :
            
        #validity_ratios, ctime, erate, bar, mar = receiver.summary(wrong_tracks, valid, True, time()-start_time, t, tracking_time=tracking_time, clustering_time=clustering_time)

    def finish(self) :
        print("Main process time : ", process_time() - self.start_time)
        for process in self.processes :
            print(process.name)
            if 'VisualisationProcess' in process.name :
                process.socket.sendall(["Stop"])

            if 'IdentificationProcess' in process.name :
                print("Writing...")
                process.summary(write=True)

            process.give_time()
            process.terminate()

            #TODO find out what are the remanent processes (2 for OF only, 9 for ID only/both)
            
            # process.join()
        #os.kill(os.getppid(), signal.SIGTERM)
        print("process is alive? ", self.is_alive())
        exit()

if __name__ == '__main__' :
    MainProcess().start()






