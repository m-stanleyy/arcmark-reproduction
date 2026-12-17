import numpy as np

TWO_PI = 2*np.pi

def angular_dist(
        theta_1,
        theta_2,
        *,
        xp=np, # optional cupy
        ):
    ''' compute angular distance between theta_1 and theta_2 using broadcasting 
    assumes theta_1 and theta_2 are in [0, 2pi)
    '''
    theta_1 = xp.asarray(theta_1, dtype=xp.float64)
    theta_2 = xp.asarray(theta_2, dtype=xp.float64)
    arg1 = xp.abs(theta_1 - theta_2)
    arg2 = TWO_PI - arg1
    d = xp.minimum(arg1, arg2)
    return d