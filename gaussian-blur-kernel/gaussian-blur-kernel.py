import math
import numpy as np

def gaussian_kernel(size: int, sigma: float) -> list:
    center=size//2
    kernel=np.zeros((size,size),dtype=float)
    for i in range(size):
        for j in range(size):
            x=i-center
            y=j-center
            kernel[i,j]=math.exp(-(x*x+y*y)/(2*sigma*sigma))

    kernel=kernel/np.sum(kernel)
    return kernel.tolist()