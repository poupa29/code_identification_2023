import dv_processing as dv
import cv2 as cv
import os
import numpy as np
import torch
import time
import argparse
import cv2
import mlflow
from datetime import timedelta
from dataloader.encodings import events_to_channels, events_to_voxel
from utils.real_time_utils import event_formatting, event_counts_to_image, create_mask_encoding, flow_to_arrow_image
from utils.utils import load_model
from configs.parser import YAMLParser
from models.timelens import UNet_time_lens_spike, UNet_time_lens_spike_RN
from models.model_dense import EVFlowNet_dense, RecEVFlowNet_lstm_dense, RecEVFlowNet_dense
from models.timelens_speed import UNet_time_lens_spikeRN_speed


#@profile
def optical_flow(events, jit=True):
    # Print the number of events received here
    print(f"# Received events in number-based slicing: {events}")

    coordinates = events.coordinates()
    xs, ys, ts, ps = event_formatting(coordinates[:, 0], coordinates[:, 1], events.timestamps(), events.polarities())

    count_encoding = torch.zeros((2, 48, 64))
    voxel_encoding = events_to_voxel(xs, ys, ts, ps, num_bins=6, sensor_size=sensor_size)
    voxel_encoding = torch.nn.MaxPool2d((10,10))(voxel_encoding)
    # forward pass
    time_start = time.time()

    if False : # sensor_size is not (128, 128):
        interpolation_method = "nearest"  # 'nearest','linear','bilinear','bicubic','trilinear','area','nearest-exact'
        # pool of square window of size=4, stride=4
        voxel_encoding = torch.nn.functional.interpolate(input=voxel_encoding.unsqueeze(0), size=[128, 128],
                                                         mode=interpolation_method).squeeze(0)

    with torch.no_grad():
        if jit:
            x = model(voxel_encoding.unsqueeze(dim=0),
                      count_encoding.unsqueeze(dim=0))
        else:
            x = model(voxel_encoding.unsqueeze(dim=0),
                      count_encoding.unsqueeze(dim=0),
                      log=False)
    print("Forward pass time: " + str(time.time()-time_start))

    if visualization:
        flow_vis = x["flow"][-1].clone()
        # if model.mask:
        event_mask = create_mask_encoding(xs, ys, ps, config)
        #if sensor_size is not (128, 128):
        flow_vis = torch.nn.functional.interpolate(input=flow_vis, size = [128, 128])
        event_mask = torch.nn.functional.interpolate(input=event_mask.unsqueeze(0), size=[128, 128]).squeeze(0)
        flow_vis *= event_mask.to(arguments.device)

        flow = flow_vis.detach()

        if arguments.dense:
            print("doing dense stuff")
            time_start = time.time()
            with torch.no_grad():
                x_dense = model_dense(flow, flow)
            print("Dense network forward pass: " + str(time.time()-time_start))
            time_start = time.time()
            flow_dense_npy = x_dense["flow"][-1].clone().detach().cpu().numpy().transpose(0, 2, 3, 1).reshape(
                (prediction_size[0], prediction_size[1], 2))
            flow_dense_npy = flow_to_arrow_image(flow_dense_npy[:, :, 0], flow_dense_npy[:, :, 1])
            flow_dense_npy = cv2.cvtColor(flow_dense_npy, cv2.COLOR_RGB2BGR)
            cv2.namedWindow("Estimated dense Flow", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Estimated dense Flow", int(config["vis"]["px"]), int(config["vis"]["px"]))
            cv2.imshow("Estimated dense Flow", flow_dense_npy)
        else:
            time_start = time.time()

        flow_npy = flow.cpu().numpy().transpose(0, 2, 3, 1).reshape((128, 128, 2))
        flow_npy = flow_to_arrow_image(flow_npy[:, :, 0], flow_npy[:, :, 1])
        flow_npy = cv2.cvtColor(flow_npy, cv2.COLOR_RGB2BGR)
        cv2.namedWindow("Estimated Flow", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Estimated Flow", int(config["vis"]["px"]), int(config["vis"]["px"]))
        cv2.imshow("Estimated Flow", flow_npy)

        count_encoding = events_to_channels(xs, ys, ps, sensor_size)
        event_count = count_encoding.unsqueeze(dim=0).detach()
        if sensor_size is not (128, 128):
            event_count = torch.nn.functional.interpolate(input=event_count, size=[128, 128], mode="nearest")

        events_npy = event_count.cpu().numpy().transpose(0, 2, 3, 1).reshape((prediction_size[0], prediction_size[1], -1))
        cv2.namedWindow("Input Events", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Input Events", int(config["vis"]["px"]), int(config["vis"]["px"]))
        cv2.imshow("Input Events", event_counts_to_image(events_npy))
        cv2.waitKey(1)
        print("Time for visualization: " + str(time.time() - time_start))

    
def network_setup(args, resolution):
    print("start of the thread")
    global model
    global model_dense
    global config
    config_parser = YAMLParser(args.config)

    run = mlflow.get_run(args.runid)
    config = config_parser.merge_configs(run.data.params)
    (config["loader"]["resolution"][0], config["loader"]["resolution"][1]) = (resolution[0], resolution[1])
    # model initialization and settings
    jit = True
    if jit:
        config["model"]["device"] = config_parser.device
        model = UNet_time_lens_spikeRN_speed(config["model"]).to(args.device)
        model = load_model(args.runid, model, args.device)
        model = torch.jit.script(model)
        torch.set_num_threads(args.num_workers)
    else:
        try:
            model = eval(config["model"]["name"])(config["model"]).to(args.device)
            model = load_model(args.runid, model, args.device)
        except:
            model = eval(config["model"]["name"] + "_old")(config["model"]).to(args.device)
            model = load_model(args.runid, model, args.device)

    model.eval()

    if args.dense:
        run_id_dense = "a2bb926ddecc4c76bf0ceb4bb8c4d915"
        run_dense = mlflow.get_run(run_id_dense)
        config_dense = config_parser.merge_configs(run_dense.data.params)
        print("calling " + config_dense["model"]["name"] + "()")
        print(config_dense["model"])
        model_dense = eval(config_dense["model"]["name"])(config_dense["model"].copy()).to(args.device)
        model_dense = load_model(run_id_dense, model_dense, args.device)
        model_dense.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # UNet_time_lens_spike_RN voxel 6: 3 encoders, 32 channels: AAEE: 0.868
    # parser.add_argument("--runid", help="mlflow run", default="cd12c94d466f4fb5a11394edb96a5b06")
    # high quality flow

    parser.add_argument("--runid", help="mlflow run", default="152f810f32e648d8a17f2652c4d8d9d4")
    
    # UNet_time_lens_spike_RN voxel 6: only 16 channels: AAEE: 0.932
    #parser.add_argument("--runid", help="mlflow run", default="5c004bb4767f47afaee1880e0b672ec7")
    # faster flow

    parser.add_argument(
        "--config",
        default="configs/eval_DVS.yml",
        help="config file, overwrites mlflow settings",
    )
    parser.add_argument(
        "--device",
        default="cpu",
    )
    parser.add_argument(
        "--window_width",
        type=int,
        default=100000,
    )
    parser.add_argument(
        "--dense",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--vis",
        type=bool,
        default=True,
    )
    arguments = parser.parse_args()

    filter = dv.EventFilterChain()
    filter.addFilter(dv.noise.BackgroundActivityNoiseFilter((640,480), backgroundActivityDuration=timedelta(microseconds=2000)))
    filter.addFilter(dv.RefractoryPeriodFilter((640,480), timedelta(microseconds=2000)))

    os.environ["OMP_NUM_THREADS"] = str(arguments.num_workers)  # export OMP_NUM_THREADS=1
    os.environ["OPENBLAS_NUM_THREADS"] = str(arguments.num_workers)  # export OPENBLAS_NUM_THREADS=1
    os.environ["MKL_NUM_THREADS"] = str(arguments.num_workers)  # export MKL_NUM_THREADS=1
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(arguments.num_workers)  # export VECLIB_MAXIMUM_THREADS=1
    os.environ["NUMEXPR_NUM_THREADS"] = str(arguments.num_workers)  # export NUMEXPR_NUM_THREADS=1

    slicer = dv.EventStreamSlicer()
    # Open any camera
    capture = dv.io.CameraCapture()
    print(f"Opened [{capture.getCameraName()}] camera, it provides:")
    # Initiate a preview window

    sensitivity = dv.io.CameraCapture.BiasSensitivity(0)
    capture.setDVSBiasSensitivity(sensitivity)  # Configure event sensitivity.
    capture.setDVSGlobalHold(True)

    # Get the event stream resolution
    sensor_size = capture.getEventResolution()
    
    prediction_size = (128, 128)
    # Print the event stream capability with resolution value
    print(f"* Events at ({sensor_size[0]}x{sensor_size[1]}) resolution")
    model_dense = None
    network_setup(args=arguments, resolution=sensor_size)
    visualization = False #arguments.vis

    #slicer.doEveryTimeInterval(timedelta(seconds=0.2), optical_flow)
    slicer.doEveryNumberOfEvents(arguments.window_width, optical_flow)

    start_time = time.time()
    while capture.isRunning():
        # Read batch of events
        events = capture.getNextEventBatch()

        # The method does not wait for data arrive, it returns immediately with
        # latest available data or if no data is available, returns a `None`
        if events is not None:
            # Print received packet time range
            filter.accept(events)
            slicer.accept(filter.generateEvents())
        else:
            # No data has arrived yet, short sleep to reduce CPU load
            time.sleep(0.001)
