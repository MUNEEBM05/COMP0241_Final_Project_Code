#%load_ext autoreload
#%autoreload 2

import numpy as np 
from scipy.io import loadmat
import matplotlib.pyplot as plt
import time
import math
from functions import dynamicProgram, dynamicProgramVec
import numpy as np



# TODO Fill in the dynamicProgram function in "functions.py"
def dynamicProgram(unaryCosts,pairwiseCosts):
    """
    This function implements the dynamic programming algorithm for stereo matching.
    It takes as input the unary costs and pairwise costs, and returns the optimal disparity map.

    Parameters:
    unaryCosts (numpy.ndarray): A 2D array of shape (D, N) where D is the number of disparity levels
                                and N is the number of pixels. Each entry unaryCosts[d, j] represents
                                the cost of assigning disparity d to pixel j.
    pairwiseCosts (numpy.ndarray): A 2D array of shape (D, D) where each entry pairwiseCosts[a, b]
                                   represents the cost of transitioning from disparity level a to b
                                   between adjacent pixels.

    Returns:
    numpy.ndarray: A 1D array of length N representing the optimal disparity assignment for each pixel.
    """
    D, N = unaryCosts.shape
    # Initialize the cost matrix and backtrack matrix
    cost = np.zeros((D, N))
    backtrack = np.zeros((D, N), dtype=int)

    # Fill in the first column of the cost matrix with unary costs
    cost[:, 0] = unaryCosts[:, 0]

    # Dynamic programming to fill in the cost matrix
    for j in range(1, N):
        # For each j along the the cost network, work out the lowest cost to reach each d.
        # Result at each j loop: we have the lowest cost to reach each (j,d) from the previous column (j-1).
        # Backtrack = store how we got to each (j,d) at this minimal cost.
        for d in range(D):
            # Calculate the total cost for each disparity level at pixel j
            total_costs = cost[:, j-1] + pairwiseCosts[:, d] + unaryCosts[d, j]
            # Find the minimum cost and corresponding disparity level
            min_cost_index = np.argmin(total_costs)
            # Store the minimum cost and backtrack information for each j,d
            cost[d, j] = total_costs[min_cost_index]
            backtrack[d, j] = min_cost_index


    # Backtrack to find the optimal disparity assignment
    optimal_disparity = np.zeros(N, dtype=int)
    optimal_disparity[N-1] = np.argmin(cost[:, N-1])
    
    for j in range(N-2, -1, -1):
        optimal_disparity[j] = backtrack[optimal_disparity[j+1], j+1]

    return optimal_disparity




