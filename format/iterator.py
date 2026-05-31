# Copyright (c) Prophesee S.A.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed
# on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and limitations under the License.

"""
AEDAT Reader
This is an example on how to read a different format.
Here we use the "aedat" library:
https://github.com/neuromorphicsystems/aedat
You can install the library like so:
python3 -m pip install aedat
"""

import aedat
import numpy as np
from metavision_core.event_io.meta_event_producer import MetaEventBufferProducer
from metavision_core.event_io import EventsIterator
from metavision_sdk_base import EventCD
from metavision_core.event_io.raw_reader import RawReaderBase
from dv import AedatFile



class AEDATBaseReader(object):
    """
    BaseReader for .aedat4 format.
    We write a base iterator returning numpy buffers of type EventCD.
    """

    def __init__(self, aedat_path):
        self.decoder = aedat.Decoder(aedat_path)
        self.t0 = None
        with AedatFile(aedat_path) as f:

            print(f.names)
            self.height, self.width = f['events'].size
            print("Camera dimension:", (self.height, self.width))

    def is_done(self):
        return False

    def __del__(self):
        pass

    def get_size(self):
        '''
        for packet in self.decoder:
            if 'frame' in packet:
                return packet['frame']['height'], packet['frame']['width']
        raise Exception('frame size not found')
        '''
        return self.height, self.width
    def seek_time(self, ts):
        if ts != 0:
            raise Exception('time seek in aedat not implemented')

    def __iter__(self):
        t0 = None
        for packet in self.decoder:
            if 'events' in packet:
                events = packet['events']
                num = len(events)
                if t0 is None:
                    t0 = events['t'][0]
                event_buffer = np.zeros((num,), dtype=EventCD)
                event_buffer['t'][:num] = (events['t'] - t0)
                event_buffer['x'][:num] = events['x']
                event_buffer['y'][:num] = events['y']
                event_buffer['p'][:num] = events['on']
                yield event_buffer
            else:
                continue

class ExtendedEventsIterator(EventsIterator):
    """
    We extend the EventsIterator to more formats.
    It can handle the following:
    - raw
    - dat
    - aedat
    - zipped csv
    - rosbag
    Attributes:
        reader : class handling the file or camera.
        delta_t (int): Duration of served event slice in us.
        max_duration (int): If not None, maximal duration of the iteration in us.
        end_ts (int): If max_duration is not None, last timestamp to consider.
        relative_timestamps (boolean): Whether the timestamp of served events are relative to the current
            reader timestamp, or since the beginning of the recording.
    Args:
        input_path (str): Path to the file to read. If `path` is an empty string or a camera serial number it will try to open
            that camera instead.
        start_ts (int): First timestamp to consider.
        mode (string): Load by timeslice of number of events. Either "delta_t", "n_events" or "mixed",
            where mixed uses both delta_t and n_events and chooses the first met criterion.
        delta_t (int): Duration of served event slice in us.
        n_events (int): Number of events in the timeslice.
        max_duration (int): If not None, maximal duration of the iteration in us.
        relative_timestamps (boolean): Whether the timestamp of served events are relative to the current
            reader timestamp, or since the beginning of the recording.
        **kwargs: Arbitrary keyword arguments passed to the underlying RawReaderBase or
            EventDatReader.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _init_readers(self, input_path, **kwargs):
        if isinstance(input_path, type("")):
            if input_path.endswith(".aedat4") :
                aedat_reader = AEDATBaseReader(input_path)
                self.reader = MetaEventBufferProducer(
                    aedat_reader, mode=self.mode, delta_t=self.delta_t, n_events=self.n_events,
                    relative_timestamps=self.relative_timestamps)
            elif input_path.endswith(".raw"):
                self.reader = RawReaderBase(input_path, delta_t=self.delta_t, ev_count=self.n_events, **kwargs)
            else:
                if input_path.endswith(".bag"):
                    print('rosbag is not installed!')
                raise BaseException("format not handled!")
        else:
            # we assume input_path is an actual device
            self.reader = RawReaderBase.from_device(input_path, delta_t=self.delta_t, ev_count=self.n_events, **kwargs)