import dv_processing as dv
import numpy as np
from time import time, process_time
import os

import mlflow
import torch
from dataloader.encodings import events_to_channels, events_to_voxel
from utils.real_time_utils import event_formatting, event_counts_to_image, create_mask_encoding, flow_to_arrow_image
from utils.utils import load_model
from configs.parser import YAMLParser
from models.timelens import UNet_time_lens_spike, UNet_time_lens_spike_RN
from models.model_dense import EVFlowNet_dense, RecEVFlowNet_lstm_dense, RecEVFlowNet_dense
from models.timelens_speed import UNet_time_lens_spikeRN_speed
from datetime import timedelta
from utils.dv_events_utils import np_to_eventStore

import os
import signal

class OpticalFlowProcess(torch.multiprocessing.Process):
    """
    Thread computing the optical flow from the latest camera's event array (with a constant number of events) .
    """
    def __init__(self, main_process):
        super(OpticalFlowProcess, self).__init__()
        self.parent = main_process
        self.resolution = main_process.resolution
        self.processed_time = 0
        self.max_pooling = torch.nn.MaxPool2d((10,10))
        self.count = 0
        self.inf_time = 0
        self.arguments = self.parent.arguments
        self.start_time = process_time()
        self.network_setup()

    def network_setup(self):
        config_parser = YAMLParser(self.arguments.config)

        run = mlflow.get_run(self.arguments.runid)
        self.config = config_parser.merge_configs(run.data.params)
        (self.config["loader"]["resolution"][0], self.config["loader"]["resolution"][1]) = self.resolution
        # model initialization and settings
        compile_mode = False
        jit = True if not compile_mode else False
        if compile_mode:
            print("Using pytorch compile mode.....")
            self.config["model"]["device"] = config_parser.device
            print(self.arguments)
            model = UNet_time_lens_spikeRN_speed(self.config["model"]).to(self.arguments.device)
            model = load_model(self.arguments.runid, model, self.arguments.device)
            self.model = torch.compile(model, mode="reduce-overhead")
            torch.set_num_threads(self.arguments.num_workers)
        elif jit:
            print("Using pytorch jit mode.....")
            self.config["model"]["device"] = config_parser.device
            print(self.arguments)
            model = UNet_time_lens_spikeRN_speed(self.config["model"]).to(self.arguments.device)
            model = load_model(self.arguments.runid, model, self.arguments.device)
            self.model = torch.jit.script(model)
            torch.set_num_threads(self.arguments.num_workers)
        else:
            try:
                model = eval(self.config["model"]["name"])(self.config["model"]).to(self.arguments.device)
                self.model = load_model(self.arguments.runid, model, self.arguments.device)
            except:
                model = eval(self.config["model"]["name"] + "_old")(self.config["model"]).to(self.arguments.device)
                self.model = load_model(self.arguments.runid, model, self.arguments.device)
        self.model.share_memory()
        self.model.eval()

        if self.arguments.dense:
            run_id_dense = "a2bb926ddecc4c76bf0ceb4bb8c4d915"
            run_dense = mlflow.get_run(run_id_dense)
            config_dense = config_parser.merge_configs(run_dense.data.params)
            print("calling " + config_dense["model"]["name"] + "()")
            print(config_dense["model"])
            self.model_dense = eval(config_dense["model"]["name"])(config_dense["model"].copy()).to(self.arguments.device)
            self.model_dense = load_model(run_id_dense, self.model_dense, self.arguments.device)
            self.model_dense.eval()

    def downsampling(self, voxel): # Available for other resolution
        voxel_encoding = self.max_pooling(voxel)
        return voxel_encoding

    def optical_flow(self, events, jit_compile=True):

        if len(events) :
            xs, ys, ts, ps = event_formatting(np.array(events[1]), np.array(events[2]), np.array(events[0]), np.array(events[3]))
        else : 
            xs, ys, ts, ps = event_formatting(np.array(()),np.array(()),np.array(()), np.array(()))
        count_encoding = torch.zeros((2, 48, 64))
        voxel_encoding = events_to_voxel(xs, ys, ts, ps, num_bins=6, sensor_size=self.resolution)
        voxel_encoding = self.max_pooling(voxel_encoding)
        #voxel_encoding.to(self.arguments.device)
        #count_encoding.to(self.arguments.device)
        # forward pass
        start_time = time()
        with torch.no_grad():
            a = time()
            if jit_compile:
                x = self.model(voxel_encoding.unsqueeze(dim=0),
                        count_encoding.unsqueeze(dim=0))
            else:
                x = self.model(voxel_encoding.unsqueeze(dim=0),
                        count_encoding.unsqueeze(dim=0),
                        log=False)
        
        self.count+=1
        self.inf_time+= time() - start_time
        # print("average inference time: ",self.inf_time/self.count)
        #print("OF time: ", self.processed_time)
        #print("OF computation time: " + str(time()- self.start_time))

        flow_npy = x["flow"][-1].clone().detach().cpu().numpy().transpose(0, 2, 3, 1).reshape((48, 64, 2))
        # print("One flow is done!")
        self.parent.flow_queue.put_nowait((flow_npy,self.processed_time))
        # self.parent.vis_events_queue.put((coordinates[:, 0], coordinates[:, 1], events.polarities(), self.config)) #visualization purpose
        # print("model call elapsed time: ", time() - a)

    def give_time(self) :
        print("optical flow time : ", (process_time() - self.start_time))

    def run(self) :
        try :
            while True :
                np_events = self.parent.of_events_queue.get(block=True)
                events = list(zip(*np_events))
                self.optical_flow(events)
                    
        except KeyboardInterrupt :
                print("Child Terminate")
                print("optical flow time : ", (process_time() - self.start_time))
                #os.kill(os.getppid(), signal.SIGTERM)
                print("KeyBoard Interrupted")
                self.parent.finish()
        """  
        try :
            self.optical_flow(self.parent.flow_events_queue.get(block=True))
        except KeyboardInterrupt :
            print("KeyBoard Interrupted")
        """
