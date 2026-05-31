from .spiking_submodules import *
import torch.nn.functional as F
from torch import nn
import numpy as np
from .model_util import skip_concat, skip_sum, CropParameters
from .submodules import ConvLayer


class up_spiking(nn.Module):
    def __init__(self, inChannels, outChannels, skip_ftn, **kwargs):
        super(up_spiking, self).__init__()
        self.skip_ftn = skip_ftn
        self.upsample_conv_spike = SpikingUpsampleConvLayer(inChannels, outChannels, kernel_size=3, stride=1, **kwargs)
        if self.skip_ftn.__name__ == "skip_concat":
            in_channels_skip = 2 * outChannels
        elif self.skip_ftn.__name__ == "skip_sum":
            in_channels_skip = outChannels
        else:
            print("skip function error: invalid skip function chosen (sum or concat)")
            raise AttributeError
        self.conv_spike = SpikingConvLayer(in_channels_skip, outChannels, kernel_size=3, stride=1, **kwargs)

    def forward(self, x, skpCn, state):
        if state is None:
            state = [None, None]
        state_conv1, state_conv2 = state
        x, state_conv1 = self.upsample_conv_spike(x, state_conv1)
        x, state_conv2 = self.conv_spike(self.skip_ftn(x, skpCn), state_conv2)
        return x, torch.stack([state_conv1, state_conv2])


class up_spiking_transposed(nn.Module):
    def __init__(self, inChannels, outChannels, skip_ftn, **kwargs):
        super(up_spiking_transposed, self).__init__()
        self.skip_ftn = skip_ftn
        self.upsample_conv_spike = SpikingTransposedConvLayer(inChannels, outChannels, kernel_size=3, stride=2,
                                                              **kwargs)
        if self.skip_ftn.__name__ == "skip_concat":
            in_channels_skip = 2 * outChannels
        elif self.skip_ftn.__name__ == "skip_sum":
            in_channels_skip = outChannels
        else:
            print("skip function error: invalid skip function chosen (sum or concat)")
            raise AttributeError
        self.conv_spike = SpikingConvLayer(in_channels_skip, outChannels, kernel_size=3, stride=1, **kwargs)

    def forward(self, x, skpCn, state):
        if state is None:
            state = [None, None]
        state_conv1, state_conv2 = state
        x, state_conv1 = self.upsample_conv_spike(x, state_conv1)
        x, state_conv2 = self.conv_spike(self.skip_ftn(x, skpCn), state_conv2)
        return x, torch.stack([state_conv1, state_conv2])


class down_spiking(nn.Module):
    def __init__(self, inChannels, outChannels, filterSize, recurrent_block_type, **kwargs):
        super(down_spiking, self).__init__()
        self.rec_conv_spike = SpikingRecurrentConvLayer(inChannels, outChannels, filterSize, stride=1,
                                                        recurrent_block_type=recurrent_block_type, **kwargs)

    def forward(self, x, state):
        x = F.avg_pool2d(x, 2)
        x, state = self.rec_conv_spike(x, state)
        return x, state


class down_spikingRN(nn.Module):
    def __init__(self, inChannels, outChannels, filterSize, recurrent_block_type, **kwargs):
        super(down_spikingRN, self).__init__()
        self.rec_conv_spike = SpikingRecurrentConvLayerRN(inChannels, outChannels, filterSize, stride=1,
                                                          recurrent_block_type=recurrent_block_type, **kwargs)

    def forward(self, x, state):
        x = F.avg_pool2d(x, 2)
        x, state = self.rec_conv_spike(x, state)
        return x, state


class UNet_time_lens_spike(nn.Module):
    """Modified spiking version of Unet from SuperSloMo.
    """
    down_type = down_spiking
    up_type = up_spiking  # or up_spiking_transposed

    def __init__(self, unet_kwargs, spiking_feedforward_block_type="lif3", recurrent_block_type="lif3"):
        super(UNet_time_lens_spike, self).__init__()
        outChannels = 2
        self.outChannels = outChannels
        self.norm = None
        self.w_scale_pred = 0.01
        self.crop = None
        self.skip_type = "concat"
        self.skip_ftn = eval("skip_" + self.skip_type)
        self.encoding = unet_kwargs["encoding"]
        self.norm_input = unet_kwargs["norm_input"]
        self.num_bins = unet_kwargs["num_bins"]
        self.mask = unet_kwargs["mask_output"]

        self.activation = unet_kwargs["activations"]
        self.act_width = unet_kwargs["act_width"]
        spiking_neuron = unet_kwargs["spiking_neuron"]
        self.spiking_kwargs = {}
        if spiking_feedforward_block_type is not None:
            self.spiking_kwargs["spiking_feedforward_block_type"] = spiking_feedforward_block_type
        if type(spiking_neuron) is dict:
            self.spiking_kwargs.update(spiking_neuron)

        self.recurrent_block_type = recurrent_block_type
        try:
            self.num_encoders = unet_kwargs["num_encoders"]
        except:
            self.num_encoders = 5
        self.num_decoders = self.num_encoders
        self.base_num_channels = unet_kwargs["base_num_channels"]
        self.channel_multiplier = 2

        if isinstance(self.base_num_channels, list):
            if 1 < len(self.base_num_channels):
                if len(self.base_num_channels) != self.num_encoders:
                    raise AssertionError(f"length of channel list {len(self.base_num_channels)} "
                                         f"does not equal the number of encoders {self.num_encoders}")
                self.encoder_input_sizes = self.base_num_channels
                self.base_num_channels = self.base_num_channels[0]
            else:
                self.base_num_channels = self.base_num_channels[0]
                self.encoder_input_sizes = [
                    int(self.base_num_channels * pow(self.channel_multiplier, i)) for i in range(self.num_encoders)
                ]
        else:
            self.encoder_input_sizes = [
                int(self.base_num_channels * pow(self.channel_multiplier, i)) for i in range(self.num_encoders)
            ]

        self.encoder_output_sizes = self.encoder_input_sizes[1:] + [self.encoder_input_sizes[-1]]
        self.decoder_input_sizes = self.encoder_output_sizes[::-1]
        self.decoder_output_sizes = self.encoder_input_sizes[::-1]

        self.encoder_kernel_sizes = [5] + [3 for i in range(self.num_encoders - 1)]

        self.conv1 = SpikingConvLayer(self.num_bins, self.base_num_channels, 7, stride=1, activation=self.activation[0],
                                      act_width=self.act_width, **self.spiking_kwargs)
        self.conv2 = SpikingConvLayer(self.base_num_channels, self.base_num_channels, 7, stride=1,
                                      activation=self.activation[0], act_width=self.act_width, **self.spiking_kwargs)

        self.encoders = nn.ModuleList()
        for i in range(self.num_encoders):
            self.encoders.append(self.down_type(self.encoder_input_sizes[i], self.encoder_output_sizes[i],
                                                self.encoder_kernel_sizes[i], activation_ff=self.activation[0],
                                                activation_rec=self.activation[1], act_width=self.act_width,
                                                recurrent_block_type=self.recurrent_block_type, **self.spiking_kwargs))

        self.decoders = nn.ModuleList()
        for i in range(self.num_decoders):
            self.decoders.append(self.up_type(self.decoder_input_sizes[i], self.decoder_output_sizes[i], self.skip_ftn,
                                              activation=self.activation[0], act_width=self.act_width,
                                              **self.spiking_kwargs))

        self.conv3 = ConvLayer(in_channels=self.base_num_channels, out_channels=outChannels, kernel_size=1, stride=1,
                               activation="tanh", norm=self.norm, w_scale=self.w_scale_pred)

        self.num_states = 2 + self.num_encoders + self.num_decoders
        self.states = [None] * self.num_states

    def detach_states(self):
        detached_states = []
        for state in self.states:
            if type(state) is tuple:
                tmp = []
                for hidden in state:
                    tmp.append(hidden.detach())
                detached_states.append(tuple(tmp))
            else:
                detached_states.append(state.detach())
        self.states = detached_states

    def reset_states(self):
        self.states = [None] * self.num_states

    def init_cropping(self, width, height, safety_margin=0):
        self.crop = CropParameters(width, height, self.num_encoders, safety_margin)

    def __str__(self):
        """
        Model prints with number of trainable parameters
        """
        model_parameters = filter(lambda p: p.requires_grad, self.parameters())
        params = sum([np.prod(p.size()) for p in model_parameters])
        return super().__str__() + "\nTrainable parameters: {}".format(params)
        # return "\nTrainable parameters: {}".format(params)

    def forward(self, event_voxel, event_cnt, log=False):
        # input encoding
        if self.encoding == "voxel":
            x = event_voxel
        elif self.encoding == "cnt" and self.num_bins == 2:
            x = event_cnt
        else:
            print("Model error: Incorrect input encoding.")
            raise AttributeError

        # normalize input
        if self.norm_input:
            mean, stddev = (
                x[x != 0].mean(),
                x[x != 0].std(),
            )
            x[x != 0] = (x[x != 0] - mean) / stddev

        if self.crop is not None:
            x = self.crop.pad(x)

        x_1, self.states[0] = self.conv1(x, self.states[0])
        s1, self.states[1] = self.conv2(x_1, self.states[1])

        # encoding network
        s_i = [s1]
        for i in range(self.num_encoders):
            s, self.states[i + 2] = self.encoders[i](s_i[i], self.states[i + 2])
            s_i.append(s)

        # decoding network
        u_i = [s_i[-1]]
        for i in range(self.num_decoders):
            u, self.states[self.num_encoders + i + 2] = self.decoders[i](u_i[i], s_i[self.num_encoders - i - 1],
                                                                         self.states[self.num_encoders + i + 2])
            u_i.append(u)

        flow = self.conv3(u_i[-1])

        # log activity
        if log:
            activity = {}
            name = [
                "0:input",
                "1:head",
                "2:s1"]
            for i in range(self.num_encoders):
                name.append(str(i + 3) + ':s' + str(i + 2))
            for i in range(self.num_decoders):
                name.append(str(i + 3 + self.num_encoders) + ':u' + str(i + 1))
            name.append(str(len(name)) + ':pred')
            for n, l in zip(name, [x, x_1, s1] + s_i[1:] + u_i[1:] + [flow]):
                activity[n] = l.detach().ne(0).float().mean().item()
        else:
            activity = None
        # crop output
        if self.crop is not None:
            flow = flow[:, :, self.crop.iy0: self.crop.iy1, self.crop.ix0: self.crop.ix1]
            flow = flow.contiguous()
        """for i in range(len(self.states)):
            print(self.states[i].shape)
        print("\n")"""
        return {"flow": [flow], "activity": activity}


class UNet_time_lens_spike_RN(UNet_time_lens_spike):
    down_type = down_spikingRN
