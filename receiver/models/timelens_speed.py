import torch.nn.functional as F
import torch
from torch import nn
import math
import numpy as np
from .model_util import CropParameters
import models.spiking_util as spiking


def skip_concat(x1, x2):
    return torch.cat([x1, x2], dim=1)


def skip_sum(x1, x2):
    return x1 + x2


class ConvLayer(nn.Module):
    """
    Convolutional layer.
    Default: bias, ReLU, no downsampling, no batch norm.
    """

    def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size,
            stride=1,
            activation="relu",
            norm=None,
            BN_momentum=0.1,
            w_scale=None,
    ):
        super(ConvLayer, self).__init__()

        bias = False if norm == "BN" else True
        padding = kernel_size // 2
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        if w_scale is not None:
            nn.init.uniform_(self.conv2d.weight, -w_scale, w_scale)
            nn.init.zeros_(self.conv2d.bias)

        if activation is not None:
            if hasattr(torch, activation):
                self.activation = getattr(torch, activation)
            else:
                self.activation = getattr(spiking, activation)
        else:
            self.activation = None

        self.norm = norm
        if norm == "BN":
            self.norm_layer = nn.BatchNorm2d(out_channels, momentum=BN_momentum)
        elif norm == "IN":
            self.norm_layer = nn.InstanceNorm2d(out_channels, track_running_stats=True)

    def forward(self, x):
        out = self.conv2d(x)

        """if self.norm in ["BN", "IN"]:
            out = self.norm_layer(out)"""

        out = self.activation(out)

        return out


class ConvLIF(nn.Module):
    """
    Convolutional spiking LIF cell.

    Design choices:
    - Arctan surrogate grad (Fang et al. 2021)
    - Hard reset (Ledinauskas et al. 2020)
    - Detach reset (Zenke et al. 2021)
    - Multiply previous voltage with leak; incoming current with (1 - leak) (Fang et al. 2020)
    - Make leak numerically stable with sigmoid (Fang et al. 2020)
    - Learnable threshold instead of bias
    - Per-channel leaks normally distributed (Yin et al. 2021)
    - Residual added to spikes (Fang et al. 2021)
    """

    def __init__(
            self,
            input_size,
            hidden_size,
            kernel_size,
            stride=1,
            activation="arctanspike",
            act_width=10.0,
            leak=(-4.0, 0.1),
            thresh=(0.8, 0.0),
            learn_leak=True,
            learn_thresh=True,
            hard_reset=True,
            detach=True,
            norm=None,
            g=None,  # Not used
            forget_recurrent=False,  # not used
            adp_recurrent=False,  # not used
            allow_external_input=False,  # not used
            one_minus_alpha=None,  # not used
    ):
        super().__init__()
        print("using LIF INITIAL version")
        # shapes
        padding = kernel_size // 2
        self.input_size = input_size
        self.hidden_size = hidden_size

        # parameters
        self.ff = nn.Conv2d(input_size, hidden_size, kernel_size, stride=stride, padding=padding, bias=False)
        if learn_leak:
            self.leak = nn.Parameter(torch.randn(hidden_size, 1, 1) * leak[1] + leak[0])
        else:
            self.register_buffer("leak", torch.randn(hidden_size, 1, 1) * leak[1] + leak[0])
        if learn_thresh:
            self.thresh = nn.Parameter(torch.randn(hidden_size, 1, 1) * thresh[1] + thresh[0])
        else:
            self.register_buffer("thresh", torch.randn(hidden_size, 1, 1) * thresh[1] + thresh[0])

        # weight init
        w_scale = math.sqrt(1 / input_size)
        nn.init.uniform_(self.ff.weight, -w_scale, w_scale)

        # spiking and reset mechanics
        assert isinstance(
            activation, str
        ), "Spiking neurons need a valid activation, see models/spiking_util.py for choices"
        self.spike_fn = getattr(spiking, activation)
        self.register_buffer("act_width", torch.tensor(act_width))
        self.hard_reset = hard_reset
        self.detach = detach

        # norm
        if norm == "weight":
            self.ff = nn.utils.weight_norm(self.ff)
            self.norm = None
        elif norm == "group":
            groups = min(1, input_size // 4)  # at least instance norm
            self.norm = nn.GroupNorm(groups, input_size)
        else:
            self.norm = None

    def forward(self, input_, prev_state):
        # input current
        if self.norm is not None:
            input_ = self.norm(input_)
        ff = self.ff(input_)

        # generate empty prev_state, if None is provided
        if prev_state is None:
            prev_state = torch.zeros(2, *ff.shape, dtype=ff.dtype, device=ff.device)
        v, z = prev_state.squeeze(0).chunk(2)
        v = v.squeeze(0)
        z = z.squeeze(0)
        # clamp thresh
        thresh = self.thresh.clamp_min(0.01)

        # get leak
        leak = torch.sigmoid(self.leak)

        # detach reset
        if self.detach:
            z = z.detach()

        # voltage update: decay, reset, add
        if self.hard_reset:
            v_out = v * leak * (1 - z) + (1 - leak) * ff  # U_k = (1-S_(k-1))*alpha*U_(k-1) + (1-alpha)*I_k
        else:
            v_out = v * leak + (1 - leak) * ff - z * thresh  # U_k = alpha*U_(k-1) + (1-alpha)*I_k - S_(k-1)*thresh

        # spike
        # z_out = self.spike_fn(v_out, thresh, self.act_width)
        # z_out = (v_out - thresh >= 1.0).float()
        z_out = (v_out - thresh).gt(0).float()
        """print(torch.allclose(z_out, z_out2))
        print(z_out.shape)
        print(z_out.dtype)
        print(z_out2.shape)
        print(z_out2.dtype)"""
        return z_out, torch.stack([v_out, z_out])


class ConvLIFRecurrent(nn.Module):
    """
    Convolutional recurrent spiking LIF cell.

    Design choices:
    - Arctan surrogate grad (Fang et al. 2021)
    - Hard reset (Ledinauskas et al. 2020)
    - Detach reset (Zenke et al. 2021)
    - Multiply previous voltage with leak; incoming current with (1 - leak) (Fang et al. 2020)
    - Make leak numerically stable with sigmoid (Fang et al. 2020)
    - Learnable threshold instead of bias
    - Per-channel leaks normally distributed (Yin et al. 2021)
    """

    def __init__(
            self,
            input_size,
            hidden_size,
            kernel_size,
            activation="arctanspike",
            act_width=10.0,
            leak=(-4.0, 0.1),
            thresh=(0.8, 0.0),
            learn_leak=True,
            learn_thresh=True,
            hard_reset=True,
            detach=True,
            norm=None,
            g=None,  # Not used
            forget_recurrent=False,  # not used
            adp_recurrent=False,  # not used
            allow_external_input=False,  # not used
            one_minus_alpha=None,  # not used
    ):
        super().__init__()
        print("using LIF recurrent INITIAL version")
        # shapes
        padding = kernel_size // 2
        self.input_size = input_size
        self.hidden_size = hidden_size

        # parameters
        self.ff = nn.Conv2d(input_size, hidden_size, kernel_size, padding=padding, bias=False)
        self.rec = nn.Conv2d(hidden_size, hidden_size, kernel_size, padding=padding, bias=False)
        if learn_leak:
            self.leak = nn.Parameter(torch.randn(hidden_size, 1, 1) * leak[1] + leak[0])
        else:
            self.register_buffer("leak", torch.randn(hidden_size, 1, 1) * leak[1] + leak[0])
        if learn_thresh:
            self.thresh = nn.Parameter(torch.randn(hidden_size, 1, 1) * thresh[1] + thresh[0])
        else:
            self.register_buffer("thresh", torch.randn(hidden_size, 1, 1) * thresh[1] + thresh[0])

        # weight init
        w_scale_ff = math.sqrt(1 / input_size)
        w_scale_rec = math.sqrt(1 / hidden_size)
        nn.init.uniform_(self.ff.weight, -w_scale_ff, w_scale_ff)
        nn.init.uniform_(self.rec.weight, -w_scale_rec, w_scale_rec)

        # spiking and reset mechanics
        assert isinstance(
            activation, str
        ), "Spiking neurons need a valid activation, see models/spiking_util.py for choices"
        self.spike_fn = getattr(spiking, activation)
        self.register_buffer("act_width", torch.tensor(act_width))
        self.hard_reset = hard_reset
        self.detach = detach

        # norm
        if norm == "weight":
            self.ff = nn.utils.weight_norm(self.ff)
            self.rec = nn.utils.weight_norm(self.rec)
            self.norm_ff = None
            self.norm_rec = None
        elif norm == "group":
            groups_ff = min(1, input_size // 4)  # at least instance norm
            groups_rec = min(1, hidden_size // 4)  # at least instance norm
            self.norm_ff = nn.GroupNorm(groups_ff, input_size)
            self.norm_rec = nn.GroupNorm(groups_rec, hidden_size)
        else:
            self.norm_ff = None
            self.norm_rec = None

    def forward(self, input_, prev_state):
        # input current
        if self.norm_ff is not None:
            input_ = self.norm_ff(input_)
        ff = self.ff(input_)

        # generate empty prev_state, if None is provided
        if prev_state is None:
            prev_state = torch.zeros(2, *ff.shape, dtype=ff.dtype, device=ff.device)
        # print(prev_state.shape)
        v, z = prev_state.squeeze(0).chunk(2)
        v = v.squeeze(0)
        z = z.squeeze(0)
        # recurrent current
        if self.norm_rec is not None:
            z = self.norm_rec(z)
        rec = self.rec(z)

        # clamp thresh
        thresh = self.thresh.clamp_min(0.01)

        # get leak
        leak = torch.sigmoid(self.leak)

        # detach reset
        if self.detach:
            z = z.detach()

        # voltage update: decay, reset, add
        if self.hard_reset:
            v_out = v * leak * (1 - z) + (1 - leak) * (ff + rec)
        else:
            v_out = v * leak + (1 - leak) * (ff + rec) - z * thresh

        # spike
        # z_out = self.spike_fn(v_out, thresh, self.act_width)
        # z_out = (v_out - thresh >= 1.0).float()
        z_out = (v_out - thresh).gt(0).float()
        """print(torch.allclose(z_out, z_out2))
        print(z_out.shape)
        print(z_out.dtype)
        print(z_out2.shape)
        print(z_out2.dtype)"""
        return z_out, torch.stack([v_out, z_out])


class up(nn.Module):
    def __init__(self, inChannels, outChannels):
        super(up, self).__init__()
        self.conv1 = nn.Conv2d(inChannels, outChannels, 3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(2 * outChannels, outChannels, 3, stride=1, padding=1)

    def forward(self, x, skpCn):
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        x = F.leaky_relu(self.conv1(x), negative_slope=0.1)
        x = F.leaky_relu(self.conv2(torch.cat((x, skpCn), 1)), negative_slope=0.1)
        return x


class down(nn.Module):
    def __init__(self, inChannels, outChannels, filterSize):
        super(down, self).__init__()
        self.conv1 = nn.Conv2d(
            inChannels,
            outChannels,
            filterSize,
            stride=1,
            padding=int((filterSize - 1) / 2),
        )
        self.conv2 = nn.Conv2d(
            outChannels,
            outChannels,
            filterSize,
            stride=1,
            padding=int((filterSize - 1) / 2),
        )

    def forward(self, x):
        x = F.avg_pool2d(x, 2)
        x = F.leaky_relu(self.conv1(x), negative_slope=0.1)
        x = F.leaky_relu(self.conv2(x), negative_slope=0.1)
        return x


class SpikingUpsampleConvLayer(nn.Module):
    """
    Upsampling spiking layer (bilinear interpolation + Conv2d) to increase spatial resolution (x2) in a decoder.
    Default: no bias, arctanspike, no downsampling, no norm, LIF.
    """

    def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size,
            stride=1,
            spiking_feedforward_block_type="lif",
            activation="arctanspike",
            **kwargs,
    ):
        super().__init__()
        print("using Spiking_upsample with activation: " + str(activation))
        FeedforwardBlock = eval("Conv" + spiking_feedforward_block_type.upper())

        print("FeedforwardBlock" + str(FeedforwardBlock))

        self.conv2d = FeedforwardBlock(
            in_channels, out_channels, kernel_size, stride=stride, activation=activation, **kwargs
        )

    def forward(self, x, prev_state):
        x_up = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        x1, state = self.conv2d(x_up, prev_state)
        return x1, state


class SpikingConvLayer(SpikingUpsampleConvLayer):
    def forward(self, x, prev_state):
        x1, state = self.conv2d(x, prev_state)
        return x1, state


class SpikingRecurrentConvLayerRN(nn.Module):
    """
    Layer comprised of a recurrent convolutional block followed by a convolution block,
    both spiking. Default: no bias, arctanspike, no downsampling, no norm, LIF.
    """

    def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            recurrent_block_type="lif",
            activation_ff="arctanspike",
            activation_rec="arctanspike",
            **kwargs,
    ):
        super().__init__()
        print("using Spiking_recur_convRN with activation: " + str(activation_ff) + " and " + str(activation_rec))

        FeedforwardBlock = eval("Conv" + recurrent_block_type.upper())
        RecurrentBlock = FeedforwardBlock if "SNU" in recurrent_block_type else eval("Conv" +
                                                                                     recurrent_block_type.upper()
                                                                                     + "Recurrent")
        print("RecurrentBlock" + str(RecurrentBlock))
        print("FeedforwardBlock" + str(FeedforwardBlock))

        kwargs.pop("spiking_feedforward_block_type", None)

        self.conv = FeedforwardBlock(
            out_channels,
            out_channels,
            kernel_size,
            stride=stride,
            activation=activation_ff,
            **kwargs,
        )
        if "SNU" in recurrent_block_type:
            self.recurrent_block = RecurrentBlock(
                in_channels,
                out_channels,
                kernel_size,
                activation=activation_rec,
                recurrent=True,
                **kwargs
            )
        else:
            self.recurrent_block = RecurrentBlock(
                in_channels,
                out_channels,
                kernel_size,
                activation=activation_rec,
                **kwargs
            )

    def forward(self, x, prev_state):
        if prev_state is None:
            prev_state = [None, None]
        # ff, rec = prev_state  # unbind op, removes dimension
        ff, rec = prev_state.chunk(2)
        x1, rec = self.recurrent_block(x, rec)
        x2, ff = self.conv(x1, ff)
        return x2, torch.stack([ff, rec])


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
        # state_conv1, state_conv2 = state
        state_conv1, state_conv2 = state.chunk(2)
        x, state_conv1 = self.upsample_conv_spike(x, state_conv1)
        x, state_conv2 = self.conv_spike(self.skip_ftn(x, skpCn), state_conv2)
        return x, torch.stack([state_conv1, state_conv2])


class down_spikingRN(nn.Module):
    def __init__(self, inChannels, outChannels, filterSize, recurrent_block_type, **kwargs):
        super(down_spikingRN, self).__init__()
        self.rec_conv_spike = SpikingRecurrentConvLayerRN(inChannels, outChannels, filterSize, stride=1,
                                                          recurrent_block_type=recurrent_block_type, **kwargs)

    def forward(self, x, state):
        x = F.avg_pool2d(x, 2)
        x, state = self.rec_conv_spike(x, state)
        return x, state


class UNet_time_lens_speed(nn.Module):
    """Modified version of Unet from SuperSloMo.
    """

    def __init__(self, unet_kwargs):
        super(UNet_time_lens_speed, self).__init__()
        outChannels = 2
        self.encoding = unet_kwargs["encoding"]
        self.norm_input = unet_kwargs["norm_input"]
        self.num_bins = unet_kwargs["num_bins"]
        self.mask = unet_kwargs["mask_output"]
        self.conv1 = nn.Conv2d(self.num_bins, 32, 7, stride=1, padding=3)
        self.conv2 = nn.Conv2d(32, 32, 7, stride=1, padding=3)
        self.down1 = down(32, 64, 5)
        self.down2 = down(64, 128, 3)
        self.down3 = down(128, 256, 3)
        self.down4 = down(256, 512, 3)
        self.down5 = down(512, 512, 3)
        self.up1 = up(512, 512)
        self.up2 = up(512, 256)
        self.up3 = up(256, 128)
        self.up4 = up(128, 64)
        self.up5 = up(64, 32)
        # todo: shouldn't this be kernel 1, also weight scaling??
        self.conv3 = nn.Conv2d(32, outChannels, 3, stride=1, padding=1)

    def detach_states(self):
        pass  # obsolete as we do not currently have any states

    def reset_states(self):
        pass  # obsolete as we do not currently have any states

    def __str__(self):
        """
        Model prints with number of trainable parameters
        """
        model_parameters = filter(lambda p: p.requires_grad, self.parameters())
        params = sum([np.prod(p.size()) for p in model_parameters])
        return super().__str__() + "\nTrainable parameters: {}".format(params)

    def forward(self, event_voxel, event_cnt):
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

        x_1 = F.leaky_relu(self.conv1(x), negative_slope=0.1)
        s1 = F.leaky_relu(self.conv2(x_1), negative_slope=0.1)
        s2 = self.down1(s1)
        s3 = self.down2(s2)
        s4 = self.down3(s3)
        s5 = self.down4(s4)
        s6 = self.down5(s5)
        u1 = self.up1(s6, s5)
        u2 = self.up2(u1, s4)
        u3 = self.up3(u2, s3)
        u4 = self.up4(u3, s2)
        u5 = self.up5(u4, s1)

        flow = self.conv3(u5)
        # todo: possibly add activation function here: tanh to compare against EV_FLownet
        flow = torch.tanh(flow)
        return {"flow": [flow]}


class UNet_time_lens_spikeRN_speed(nn.Module):
    """Modified spiking version of Unet from SuperSloMo.
    """
    down_type = down_spikingRN
    up_type = up_spiking  # or up_spiking_transposed

    def __init__(self, unet_kwargs, spiking_feedforward_block_type="lif", recurrent_block_type="lif"):
        super(UNet_time_lens_spikeRN_speed, self).__init__()
        outChannels = 2
        self.device = unet_kwargs["device"]
        self.batch_size = 1  # hard coded here
        self.resolution = [48, 64]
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
                                      **self.spiking_kwargs)
        self.conv2 = SpikingConvLayer(self.base_num_channels, self.base_num_channels, 7, stride=1,
                                      activation=self.activation[0], **self.spiking_kwargs)

        self.encoders = nn.ModuleList()
        for i in range(self.num_encoders):
            self.encoders.append(self.down_type(self.encoder_input_sizes[i], self.encoder_output_sizes[i],
                                                self.encoder_kernel_sizes[i], activation_ff=self.activation[0],
                                                activation_rec=self.activation[1],
                                                recurrent_block_type=self.recurrent_block_type, **self.spiking_kwargs))

        self.decoders = nn.ModuleList()
        for i in range(self.num_decoders):
            self.decoders.append(self.up_type(self.decoder_input_sizes[i], self.decoder_output_sizes[i], self.skip_ftn,
                                              activation=self.activation[0], **self.spiking_kwargs))

        self.conv3 = ConvLayer(in_channels=self.base_num_channels, out_channels=outChannels, kernel_size=1, stride=1,
                               activation="tanh", norm=self.norm, w_scale=self.w_scale_pred)

        self.num_states = 2 + self.num_encoders + self.num_decoders

        self.states = []
        self.reset_states()

        for i in range(len(self.states)):
            print(self.states[i].shape)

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
        self.states = []

        self.states.append(
            torch.zeros((2, self.batch_size, self.base_num_channels, self.resolution[0], self.resolution[1]),
                        device=self.device))
        self.states.append(
            torch.zeros((2, self.batch_size, self.base_num_channels, self.resolution[0], self.resolution[1]),
                        device=self.device))

        for i in range(self.num_encoders):
            self.states.append(torch.zeros((2, 2, self.batch_size, self.encoder_output_sizes[i],
                                            int(self.resolution[0] / pow(2, i + 1)),
                                            int(self.resolution[1] / pow(2, i + 1))), device=self.device))

        for i in range(self.num_decoders):
            self.states.append(torch.zeros((2, 2, self.batch_size, self.decoder_output_sizes[i],
                                            int(self.resolution[0] / pow(2, self.num_decoders - i - 1)),
                                            int(self.resolution[1] / pow(2, self.num_decoders - i - 1))),
                                           device=self.device))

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

    def forward(self, event_voxel, event_cnt):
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
        for i, encoder in enumerate(self.encoders):
            s, self.states[i + 2] = encoder(s_i[i], self.states[i + 2])
            s_i.append(s)

        # decoding network
        u_i = [s_i[-1]]
        for i, decoder in enumerate(self.decoders):
            u, self.states[self.num_encoders + i + 2] = decoder(u_i[i], s_i[self.num_encoders - i - 1],
                                                                self.states[self.num_encoders + i + 2])
            u_i.append(u)

        flow = self.conv3(u_i[-1])

        # crop output
        if self.crop is not None:
            flow = flow[:, :, self.crop.iy0: self.crop.iy1, self.crop.ix0: self.crop.ix1]
            flow = flow.contiguous()

        return {"flow": [flow], "activity": [torch.tensor(0)]}


class UNet_time_lens_spike_RN_multi_speed(UNet_time_lens_spikeRN_speed):
    def __init__(self, unet_kwargs):
        super().__init__(unet_kwargs)

        self.decoders = nn.ModuleList()
        for i in range(self.num_decoders):
            if i == 0:
                self.decoders.append(
                    self.up_type(self.decoder_input_sizes[i], self.decoder_output_sizes[i], self.skip_ftn,
                                 activation=self.activation[0], **self.spiking_kwargs))
            else:
                self.decoders.append(
                    self.up_type(self.decoder_input_sizes[i] + self.outChannels, self.decoder_output_sizes[i],
                                 self.skip_ftn, activation=self.activation[0], **self.spiking_kwargs))

        self.preds = nn.ModuleList()
        for i in range(self.num_decoders):
            self.preds.append(
                ConvLayer(in_channels=self.decoder_output_sizes[i], out_channels=self.outChannels, kernel_size=1,
                          stride=1, activation="tanh", norm=self.norm, w_scale=self.w_scale_pred)
            )

    def forward(self, event_voxel, event_cnt):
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

        s_i = [s1]
        for i, encoder in enumerate(self.encoders):
            s, self.states[i + 2] = encoder(s_i[i], self.states[i + 2])
            s_i.append(s)

        u_i = [s_i[-1]]
        p_i = []

        # decoding network
        u_i = [s_i[-1]]
        for i, (decoder, pred) in enumerate(zip(self.decoders, self.preds)):
            if i == 0:
                u, self.states[self.num_encoders + i + 2] = decoder(u_i[i], s_i[self.num_encoders - i - 1],
                                                                    self.states[self.num_encoders + i + 2])
            else:
                u, self.states[self.num_encoders + i + 2] = decoder(skip_concat(p_i[i - 1], u_i[i]),
                                                                    s_i[self.num_encoders - i - 1],
                                                                    self.states[self.num_encoders + i + 2])
            p_i.append(pred(u))
            u_i.append(u)

        # upsample flow estimates to the original input resolution
        flow_list = []
        for flow in p_i:
            flow_list.append(
                torch.nn.functional.interpolate(
                    flow,
                    scale_factor=(
                        p_i[-1].shape[2] / flow.shape[2],
                        p_i[-1].shape[3] / flow.shape[3],
                    ),
                )
            )

        # crop output
        if self.crop is not None:
            for i, flow in enumerate(flow_list):
                flow_list[i] = flow[:, :, self.crop.iy0: self.crop.iy1, self.crop.ix0: self.crop.ix1]
                flow_list[i] = flow_list[i].contiguous()  # Returns contiguous in memory tensor containing the same data

        return {"flow": flow_list, "activity": [torch.tensor(0)]}
