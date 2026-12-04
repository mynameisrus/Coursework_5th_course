import numpy as np

def BSC_channel (channel_data_in, p) :
    mask = (np.random.random(len(channel_data_in)) < p).astype(int)
    channel_data_out = channel_data_in ^ mask
    return channel_data_out;