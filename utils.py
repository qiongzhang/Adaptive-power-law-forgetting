import numpy as np


#utils is a list of functions called by other files. generally does what it says on the tin


#returns distances for all participants simultaneously
def sim_dists(stimvals, stims, w): #exemplar or prototype based on input from stims
     return np.sum(np.abs(stimvals[:,:,np.newaxis,:] - stims) * w, axis = 3)

#returns distances for an individual
def ind_dists(stimvals, stims, w):  # exemplar or prototype based on input from stims
    return np.sum(np.abs(stimvals[:, np.newaxis, :] - stims) * w, axis = 2)

def ind_Bprot_dists(stimvals, stims, w, B):  # exemplar or prototype based on input from stims

    isA = np.apply_along_axis(lambda x: np.all(stimvals == x, axis=1), axis=1,
                        arr=stims)[0:7].sum(axis=0)
    isB = isA==0
    s0 = stimvals.shape[0]
    prots = np.zeros((s0,2,6))
    expvals = np.array(range(0,s0)) ** -B
    prots[0,:,:] = .5

    for i in range(1,s0):
        sv_exp = stimvals[0:i] * expvals[i:0:-1,None]
        prots[i,0] = np.sum(sv_exp*isA[0:i,None], axis = 0) / np.sum(isA[0:i]* expvals[i:0:-1], axis = 0)
        prots[i,1] = np.sum(sv_exp*isB[0:i,None], axis = 0) / np.sum(isB[0:i]* expvals[i:0:-1], axis = 0)
    prots[np.isnan(prots)] = .5

    return np.sum(np.abs(stimvals[:, np.newaxis, :] - prots) * w, axis = 2)


#returns distances per-trial
def perT_dists(stimvals, stims, w):  # exemplar or prototype based on input from stims
    return np.sum(np.abs(stimvals[:, np.newaxis, :] - stims) * w[:,np.newaxis,:], axis = 2)

def perT_Bprot_dists(stimvals, stims, w, B):  # exemplar or prototype based on input from stims

    isA = np.apply_along_axis(lambda x: np.all(stimvals == x, axis=1), axis=1,
                        arr=stims)[0:7].sum(axis=0)
    isB = isA==0
    s0 = stimvals.shape[0]
    prots = np.zeros((s0,2,6))
    expvals = np.array(range(0,s0)) ** -B
    prots[0,:,:] = .5

    for i in range(1,s0):
        sv_exp = stimvals[0:i] * expvals[i:0:-1,None]
        prots[i,0] = np.sum(sv_exp*isA[0:i,None], axis = 0) / np.sum(isA[0:i]* expvals[i:0:-1], axis = 0)
        prots[i,1] = np.sum(sv_exp*isB[0:i,None], axis = 0) / np.sum(isB[0:i]* expvals[i:0:-1], axis = 0)
    prots[np.isnan(prots)] = .5

    return np.sum(np.abs(stimvals[:, np.newaxis, :] - prots) * w[:,np.newaxis,:], axis = 2)

#makes an empty matrix of distances
def gen_empty_distmat(stims):
    distmat = np.empty((stims.shape[0],stims.shape[0],stims.shape[1],2))
    for i in range(0, stims.shape[0]):
        for j in range(0, stims.shape[0]):
            distmat[i, j, :, 0] = stims[i]
            distmat[i, j, :, 1] = stims[j]
    return(distmat)

#returns mean square error given predictions and responses
def get_simMSE(preds, resps):
    if np.any(np.isnan(preds[:,0])):
        preds[:,0] = 0.5
    return np.sum((preds - resps) ** 2, axis = 1) / preds.shape[1]

#as above but for individuals
def get_indMSE(preds, resps):
    if (np.isnan(preds[0])):
        preds[0] = 0.5
    return np.sum((preds - resps) ** 2, axis = 0) / preds.shape[0]

#returns individual sum square error given predictions, responses and what stimuli are where
def get_indSSE(preds, resps, stimvals):
    if (np.isnan(preds[0])):
        preds[0] = 0.5
    uni = np.unique(stimvals, axis = 0)
    sseStim = np.zeros(uni.shape[0])
    for i, stim in enumerate(uni):
        idx = np.all(stimvals == stim, axis = 1)
        count = np.sum(idx)
        sseStim[i] = ((np.sum(preds[idx])/count) - (np.sum(resps[idx])/count)) ** 2
    return np.sum(sseStim)

#returns MSE but calculated with a flat 56 trial divide not actual trial numbers (as described in devraj et al. 2024 text)
def get_indMSEbad(preds, resps):
    if (np.isnan(preds[0])):
        preds[0] = 0.5
    return np.sum((preds - resps) ** 2, axis = 0) / 56


#misc function for re-arranging inputs for optimisations
def jankWrap(x0,model, args):
    return model(x0,*args)

#per trial MSE
def get_perTMSE(preds, resps):
    if (np.isnan(preds[0])):
        preds[0] = 0.5
    return (preds - resps) ** 2

#log liklihood
def get_simLL(preds, resps):
    preds = np.clip(preds, np.finfo(np.float64).tiny,1 - np.finfo(np.float64).eps)

    return np.sum(resps * np.log(preds) + (1 - resps) * np.log(1 - preds), axis = 1)

def get_simLL2(preds, resps):

    preds[preds == 0.0] = 0.5
    preds[preds == 1.0] = 0.5
    preds[np.isnan(preds)] = 0.5
    preds = np.clip(preds, np.finfo(np.float64).tiny,1 - np.finfo(np.float64).eps)

    return np.sum(resps * np.log(preds) + (1 - resps) * np.log(1 - preds), axis = 1)

#individual log likelihood
def get_indLL(preds, resps):

    preds = np.clip(preds, np.finfo(np.float64).tiny,1 - np.finfo(np.float64).eps)
    return np.sum(resps * np.log(preds) + (1 - resps) * np.log(1 - preds), axis = 0)


#individual log likelihood
def get_trueindLL(preds, resps):

    preds = np.clip(preds, np.finfo(np.float64).tiny,1 - np.finfo(np.float64).eps)
    return resps * np.log(preds) + (1 - resps) * np.log(1 - preds)


def get_indLL2(preds, resps):

    preds[preds == 0.0] = 0.5
    preds[preds == 1.0] = 0.5
    preds = np.clip(preds, np.finfo(np.float64).tiny,1 - np.finfo(np.float64).eps)

    preds[np.isnan(preds)] = 0.5

    return np.sum(resps * np.log(preds) + (1 - resps) * np.log(1 - preds), axis = 0)

#exemplar model predictions
def sim_GCM(dists, c, inc): #shape = 120subjs, 616 trials, 6 dims
    sims = np.exp(-c * dists)
    sims = sims * (inc != -1)
    probs = sims[:,:,0:7].sum(axis = 2) / sims.sum(axis = 2)
    return (1-probs)

#individual exemplar model predictions given distances, sensitivity and what stimuli have been seen on each trial
def ind_GCM(dists, c, inc): #shape = 616 trials, 6 dims
    sims = np.exp(-c * dists)
    sims = sims * (inc != -1)
    probs = sims[:,0:7].sum(axis = 1) / sims.sum(axis = 1)
    return (1-probs)

#per trial - same as above.
def perT_GCM(dists, c, inc): #shape = 616 trials, 6 dims
    sims = np.exp(-c[:,np.newaxis] * dists)
    sims = sims * (inc != -1)
    probs = sims[:,0:7].sum(axis = 1) / sims.sum(axis = 1)
    return (1-probs)

#per trial exemplar with forgetting - B is memory decay parameter.
def perT_M_GCM(dists, c, B, inc): #shape = 616 trials, 6 dims
    sims = np.exp(-c[:,np.newaxis] * dists)
    indices = (inc != -1)
    sims = sims * indices
    sims[indices] = (sims * (inc ** (-B[:, np.newaxis])))[indices]
    probs = sims[:,0:7].sum(axis = 1) / sims.sum(axis = 1)
    return (1-probs)

#exemplar with forgetting
def ind_GCM_M(dists, c, B, inc): #shape = 616 trials, 6 dims
    sims = np.exp(-c * dists)
    indices = (inc != -1)
    sims = sims * indices
    sims[indices] = sims[indices] * (inc[indices] ** (-B))
    probs = sims[:,0:7].sum(axis = 1) / sims.sum(axis = 1)
    return (1-probs)

def perT_M_S_GCM(dists, c, B,S, inc): #shape = 616 trials, 6 dims
    sims = np.exp(-c[:,np.newaxis] * dists)
    indices = (inc != -1)
    sims = sims * indices
    sims[indices] = (sims * (inc ** (-B[:, np.newaxis])))[indices]
    probs = (sims[:,0:7]**S[:,None]).sum(axis = 1) / ((sims[:,0:7]**S[:,None]).sum(axis = 1)  + (sims[:,7:]**S[:,None]).sum(axis = 1) )
    return (1-probs)

#exemplar with forgetting
def ind_GCM_M_S(dists, c, B, S,inc): #shape = 616 trials, 6 dims
    sims = np.exp(-c * dists)
    indices = (inc != -1)
    sims = sims * indices
    sims[indices] = sims[indices] * (inc[indices] ** (-B))
    probs = (sims[:,0:7]**S).sum(axis = 1) / ((sims[:,0:7]**S).sum(axis = 1)  + (sims[:,7:]**S).sum(axis = 1) )
    return (1-probs)



#prototype model
def sim_prototype(dists, c): #shape = 120subjs, 616 trials, 6 dims
    sims = np.exp(-c * dists)
    probs = sims[:,:,0].sum(axis = 2) / sims.sum(axis = 2)
    return (1-probs)

#predictions from prototype model given distances and sensitivity parameter
def ind_prototype(dists, c): #shape = 616 trials, 6 dims
    sims = np.exp(-c * dists)
    probs = sims[:,0] / sims.sum(axis = 1)
    return (1-probs)

#per trial prototype model
def perT_prototype(dists, c): #shape = 616 trials, 6 dims
    sims = np.exp(-c[:,np.newaxis] * dists)
    probs = sims[:,0] / sims.sum(axis = 1)
    return (1-probs)
