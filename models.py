import numpy as np
import utils

#the _wrappers are just to allow for easy application of optimisation and fitting.
#perT functions are for fitting not plotting - they allow segments to be rearranged for visualisation

#this is the basic exemplar model with c and w stored in the x0 (param list), stimvals and stims determine what the stimuli
#were coded as, and which were presented to the participant. Resps is the actual classification responses, last_seen is used
#to determine which exeplars have been seen, get_preds returns predictions for debugging, ssefit returns sse rather than
# the default mse.
def indGCM_wrapper(x0, stimvals, stims, resps, last_seen,get_preds = False, ssefit=False):
    c = x0[0]
    w = x0[1:7]
    dists = utils.ind_dists(stimvals, stims, w)
    preds = utils.ind_GCM(dists, c, last_seen)
    if (get_preds == True):
        return (preds)
    if ssefit:
        mse = utils.get_indSSE(preds, resps, stimvals)
        return mse
    else:
        mse = utils.get_indMSE(preds, resps)
        return mse


#prototype model for plotting - x0 contains sensitivity and attention weights, rest determined from data.
def perTProt_wrapper(x0, stimvals, stims, resps):
    c = x0[:,0]
    w = x0[:,1:7]
    dists = utils.perT_dists(stimvals, stims, w)
    preds = utils.perT_prototype(dists, c)
    mse = utils.get_perTMSE(preds, resps)
    return mse, preds

#exemplar for plotting
def perTGCM_wrapper(x0, stimvals, stims, resps, last_seen):
    c = x0[:,0]
    w = x0[:,1:7]
    dists = utils.perT_dists(stimvals, stims, w)
    preds = utils.perT_GCM(dists, c, last_seen)
    mse = utils.get_perTMSE(preds, resps)
    return mse, preds

#exemplar with forgetting for plotting.
def perTGCM_M_wrapper(x0, stimvals, stims, resps, last_seen):
    c = x0[:,0]
    B = x0[:,1]
    w = x0[:,2:8]
    dists = utils.perT_dists(stimvals, stims, w)
    preds = utils.perT_M_GCM(dists, c,B, last_seen)
    mse = utils.get_perTMSE(preds, resps)
    return mse, preds

def perTProt_M_wrapper(x0, stimvals, stims, resps):
    c = x0[:,0]
    B = x0[:,1]
    w = x0[:,2:8]
    dists = utils.perT_Bprot_dists(stimvals, stims, w, B)
    preds = utils.perT_prototype(dists, c)
    mse = utils.get_perTMSE(preds, resps)
    return mse, preds



#exemplar with forgetting for plotting.
def perTGCM_M_fix_wrapper(x0, stimvals, stims, resps, last_seen):
    c = x0[:,0]
    B = np.ones(c.shape) * 0.7
    w = x0[:,1:7]
    dists = utils.perT_dists(stimvals, stims, w)
    preds = utils.perT_M_GCM(dists, c,B, last_seen)
    mse = utils.get_perTMSE(preds, resps)
    return mse, preds
#exemplar forgetting for fit. B is recency/forgetting strength decay param



def perTGCM_M_G_wrapper(x0, stimvals, stims, resps, last_seen):
    c = x0[:,0]
    B = x0[:,1]
    g = x0[:,2]
    w = x0[:,3:9]
    dists = utils.perT_dists(stimvals, stims, w)
    preds = utils.perT_M_GCM(dists, c,B, last_seen)
    preds = g/2 + (1-g) * preds
    mse = utils.get_perTMSE(preds, resps)
    return mse, preds


def indGCM_M_G_wrapper(x0, stimvals, stims, resps, last_seen,get_preds = False, ssefit = False):
    c = x0[0]
    B = x0[1]
    g = x0[2]
    w = x0[3:9]
    dists = utils.ind_dists(stimvals, stims, w)
    preds = utils.ind_GCM_M(dists, c, B, last_seen)
    preds = g/2 + (1-g) * preds
    if (get_preds == True):
        return (preds)
    else:
        if ssefit:
            mse = utils.get_indSSE(preds, resps, stimvals)
        else: mse = utils.get_indMSE(preds, resps)
        return mse

def perTGCM_M_S_wrapper(x0, stimvals, stims, resps, last_seen):
    c = x0[:, 0]
    B = x0[:, 1]
    S = x0[:, 2]
    w = x0[:, 3:9]
    dists = utils.perT_dists(stimvals, stims, w)
    preds = utils.perT_M_S_GCM(dists, c, B, S,last_seen)
    mse = utils.get_perTMSE(preds, resps)
    return mse, preds

def indGCM_M_S_wrapper(x0, stimvals, stims, resps, last_seen, get_preds=False, ssefit=False):
    c = x0[0]
    B = x0[1]
    S = x0[2]
    w = x0[3:9]
    dists = utils.ind_dists(stimvals, stims, w)
    preds = utils.ind_GCM_M_S(dists, c, B, S, last_seen)
    if (get_preds == True):
        return (preds)
    else:
        if ssefit:
            mse = utils.get_indSSE(preds, resps, stimvals)
        else:
            mse = utils.get_indMSE(preds, resps)
        return mse

def indGCM_M_wrapper(x0, stimvals, stims, resps, last_seen,get_preds = False, ssefit = False):
    c = x0[0]
    B = x0[1]
    w = x0[2:8]
    dists = utils.ind_dists(stimvals, stims, w)
    preds = utils.ind_GCM_M(dists, c, B, last_seen)
    if (get_preds == True):
        return (preds)
    if ssefit:
        mse = utils.get_indSSE(preds, resps, stimvals)
    else:
        mse = utils.get_indMSE(preds, resps)
    return mse


def ind_M_Prot_wrapper(x0, stimvals, stims, resps,get_preds = False, ssefit = False):
    c = x0[0]
    B = x0[1]
    w = x0[2:8]
    dists = utils.ind_Bprot_dists(stimvals, stims, w, B)
    preds = utils.ind_prototype(dists, c)
    mse = utils.get_perTMSE(preds, resps)
    if (get_preds == True):
        return (preds)
    if ssefit:
        mse = utils.get_indSSE(preds, resps, stimvals)
    else:
        mse = utils.get_indMSE(preds, resps)
    return mse



def indGCM_M_fixwrapper(x0, stimvals, stims, resps, last_seen,get_preds = False, ssefit = False):
    c = x0[0]
    B = 0.7
    w = x0[1:7]
    dists = utils.ind_dists(stimvals, stims, w)
    preds = utils.ind_GCM_M(dists, c, B, last_seen)
    if (get_preds == True):
        return (preds)
    if ssefit:
        mse = utils.get_indSSE(preds, resps, stimvals)
    else:
        mse = utils.get_indMSE(preds, resps)
    return mse



#prototype for fitting
def indProt_wrapper(x0, stimvals, stims, resps,get_preds = False, ssefit = False):
    c = x0[0]
    w = x0[1:7]
    dists = utils.ind_dists(stimvals, stims, w)
    preds = utils.ind_prototype(dists, c)
    if (get_preds == True):
        return (preds)
    if ssefit:
        mse = utils.get_indSSE(preds, resps, stimvals)
        return mse
    else:
        mse = utils.get_indMSE(preds, resps)
        return mse

#ok so this is ugly sorry, mixtures were not part of the original plan so the code is...
#to explain: this function allow multiple models to be passed into the optimiser, with parameters determining how each are used.
#x0 contains all parameters, x0slices determines which model each belong to
#stimvals, resps and stims are just data
#model1 and model2 are the mixture components
#m1args and m2args are misc. arguments for the models that arent parameters to optimise
#get_preds determines whether predictions or fit statistics are returned so this function can be used for debugging
#weights and selection allows subsets of data to be fit but were not used in the reply.
#mixtype - prop means the mixture parameter is just a decimal representing how much each model is used (as described in reply)
#'pperseg' is same as above, but used for experimental condition. it allows separate mixture parameters per-segment even if the other params
#are only estimated per-participant
#shareW - should both models share attention weights? - unused
#mixmse - unused
#ssefit - fit using SSE? used for more appropriate parameters when plotting via SSE
def mixture_wrapper(x0, x0slices, stimvals,resps, stims, model1, model2, m1args, m2args, get_preds = True, weights = None, selection = None, mixtype = 'prop', segs = None, shareW = False, ssefit=False):
    if mixtype == 'prop':
        mix = x0[0]
    elif mixtype == 'after':
        mixat = (x0[0] - 0.2) * 15
        mix = segs >= mixat
    elif mixtype == 'ls':
        mixat = (x0[0] -0.2) * 800
        mix = m2args['ls_t'] >= mixat
    elif mixtype == 'pperseg':
        mix = x0[x0slices[2]][segs]
    if selection is not None:
        if mixtype != 'prop':
            mix = mix[selection]

    x0m1 = x0[x0slices[0]]
    x0m2 = x0[x0slices[1]]

    if shareW:
        if x0m2.shape == (): x0m2 = np.insert(x0m1[-6:],0,x0m2)
        else: x0m2 = np.concatenate((x0m2,x0m1[-6:]))

    # if mixmse:
    #     predsM1 = model1(x0m1, stimvals, stims[0], resps, *m1args, get_preds=False)
    #     predsM2 = model2(x0m2, stimvals, stims[1], resps, *m2args, get_preds=False)
    #     preds = ((predsM1 * mix) + (predsM2 * (1 - mix)))
    #     return preds
    # else:
    predsM1 = model1(x0m1,stimvals,stims[0], resps,*m1args, get_preds = True)
    predsM2 = model2(x0m2,stimvals,stims[1],resps, *m2args, get_preds = True)
    predsM1[np.isnan(predsM1)] = 0.5
    predsM2[np.isnan(predsM2)] = 0.5
    predsM1[predsM1 > 1] = 1
    predsM2[predsM2 > 1] = 1
    predsM1[predsM1 < 0] = 0
    predsM2[predsM2 < 0] = 0

    preds = ((predsM1*mix) + (predsM2*(1-mix)))

    if (get_preds ==True):
        return preds
    if ssefit:
        mse = utils.get_indSSE(preds, resps, stimvals)
        return mse
    if weights is not None:
        if selection is not None:
            mse = utils.get_weightedMSE(preds, resps[selection], weights)
        else:
            mse = utils.get_weightedMSE(preds, resps, weights)
    else:
        mse = utils.get_indMSE(preds, resps)
    return mse

#similar to above but different outputs for plotting data. ls_t is the last_seen array. segs determines how segments are arranged.
# exem2 is unused, can allow a mix of multiple exemplar models
def mixture_wrapper_fit(x0, x0slices, stimvals,resps, stims, model1, model2, ls_t = None, mixtype = 'prop', segs = None, shareW = False, exem2 = False):
    if mixtype == 'prop':
        mix = x0[:,0]
    elif mixtype == 'after':
        mixat = (x0[:,0] - 0.2) * 15
        mix = segs >= mixat
    elif mixtype == 'ls':
        mixat = (x0[:,0] - 0.2) * 800
        mix = ls_t >= mixat
    elif mixtype == 'pperseg':
        mix = x0[:,x0slices[2]][np.arange(0,segs.shape[0]),segs]

    x0m1 = x0[:,x0slices[0]]
    x0m2 = x0[:,x0slices[1]]
    if shareW:
        x0m2 = np.concatenate((x0m2,x0m1[:,-6:]), axis = 1)
    if exem2:
        _, predsM1 = model1(x0m1, stimvals, stims[0], resps, ls_t)
    else:
        _, predsM1 = model1(x0m1,stimvals,stims[0], resps)

    _, predsM2 = model2(x0m2,stimvals,stims[1],resps, ls_t)

    predsM1[np.isnan(predsM1)] = 0.5
    predsM2[np.isnan(predsM2)] = 0.5
    predsM1[predsM1 > 1] = 1
    predsM2[predsM2 > 1] = 1
    predsM1[predsM1 < 0] = 0
    predsM2[predsM2 < 0] = 0


    preds = ((predsM1*mix) + (predsM2*(1-mix)))

    mse = utils.get_perTMSE(preds, resps)

    return mse, preds