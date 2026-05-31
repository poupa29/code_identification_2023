import numpy as np
import aedat

from metavision_core.event_io.meta_event_producer import MetaEventBufferProducer
from metavision_core.event_io import EventsIterator
from metavision_sdk_base import EventCD
from metavision_core.event_io.raw_reader import RawReaderBase
from dv import AedatFile

#Inspired from https://github.com/prophesee-ai/openeb/blob/main/sdk/modules/core/python/samples/metavision_interop/
#and from https://gitlab.com/inivation/dv/dv-python


class AEDATReader(object):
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
            self.events = np.hstack([packet for packet in f['events'].numpy()])
            print("Camera dimension:", (self.height, self.width))
            
            print("Number of events: ", len(self.events['x']))

    def is_done(self):
        return False

    def __del__(self):
        pass

    def get_size(self):
        return self.height, self.width

    def seek_time(self, ts):
        if ts != 0:
            raise Exception('time seek in aedat not implemented')

    def __iter__(self):
        #Difference with .dat format : events are not grouped into packet
        num = 100
        for i in range(0,len(self.events['timestamp']), 100) :
            t0 = None    
            if t0 is None:
                t0 = self.events['timestamp'][i]
            event_buffer = np.zeros((num,), dtype=EventCD)
            event_buffer['t'][:num] = self.events['timestamp'][:100]-t0
            event_buffer['x'][:num] = self.events['x'][:100]
            event_buffer['y'][:num] = self.events['y'][:100]
            event_buffer['p'][:num] = self.events['polarity'][:100]
            yield event_buffer

class AEDATEventsIterator(EventsIterator):
    """
    Inspired from https://github.com/prophesee-ai/openeb/blob/main/sdk/modules/core/python/samples/metavision_interop/extended_events_iterator.py 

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
                aedat_reader = AEDATReader(input_path)
                self.reader = MetaEventBufferProducer(
                    aedat_reader, mode=self.mode, delta_t=self.delta_t, n_events=self.n_events,
                    relative_timestamps=self.relative_timestamps)
            else:
                raise BaseException("format not handled!")
        else:
            # we assume input_path is an actual device
            self.reader = RawReaderBase.from_device(input_path, delta_t=self.delta_t, ev_count=self.n_events, **kwargs)
    
def viz_events(events, height, width):
    img = np.full((height, width, 3), 128, dtype=np.uint8)
    img[events['y'], events['x']] = 255 * events['p'][:, None]
    return img


